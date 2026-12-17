//! PLY: ascii, binary little and big endian; see [`crate::io`] for the attribute mapping.

use std::collections::BTreeSet;
use std::io::{Read, Write};

use super::{
    Builtin, Bytes, Columns, Encoding, Field, Scalar, Slot, UserColumn, Values, check_fits,
    columns, end_row, format_error, next_row, parse_token, plan, rows, split_header, tokens,
    write_body,
};
use crate::core::{PointCloud, Result};
use crate::mesh::TriangleMesh;

/// Reads a PLY file.
///
/// # Errors
/// [`crate::Error::Format`] when the header is malformed, uses unknown types or has no
/// `vertex` element with `x`, `y` and `z`, when the data is shorter than the header says, an
/// ascii row holds more or fewer values than its element, or the data holds invalid values;
/// [`crate::Error::Io`] when reading fails. Data after the last element is ignored.
pub fn read(r: impl Read) -> Result<PointCloud> {
    Ok(read_parts(r, false)?.0)
}

/// Reads a PLY mesh: the vertices as [`read`] does, and the `vertex_indices` (or
/// `vertex_index`) lists of the `face` element, polygons split into triangle fans
/// `(v0, v1, v2), (v0, v2, v3), ...`. A file without a face element gives a mesh without
/// triangles; other face properties, such as face colors, are skipped.
///
/// # Errors
/// As [`read`], and [`crate::Error::Format`] when a face has fewer than 3 vertices, its
/// indices are not integers or index a vertex that does not exist, or the face element has
/// no `vertex_indices` list.
pub fn read_mesh(r: impl Read) -> Result<TriangleMesh> {
    let (cloud, triangles) = read_parts(r, true)?;
    mesh(cloud, triangles)
}

/// The vertices, and with `faces` the fan-triangulated face lists.
fn read_parts(r: impl Read, faces: bool) -> Result<(PointCloud, Vec<u32>)> {
    let (lines, body) = split_header(r, |l| l == "end_header")?;
    let (big, elements) = parse_header(&lines)?;
    if elements.iter().filter(|e| e.name == "vertex").count() != 1 {
        return Err(format_error("a PLY point cloud needs one vertex element"));
    }
    let face_lists = |e: &Element| {
        let lists = e
            .props
            .iter()
            .filter(|p| matches!(p, Prop::List(l) if l.indices));
        e.name != "face" || lists.count() == 1
    };
    if faces && !elements.iter().all(face_lists) {
        return Err(format_error(
            "the face element needs one vertex_indices list",
        ));
    }
    let mut triangles = Vec::new();
    let mut polygon = Vec::new();
    let mut cloud = Columns::default();
    let mut bytes = Bytes {
        data: &body,
        pos: 0,
        big: big.unwrap_or(false),
    };
    let mut lines = rows(&body);
    for el in &elements {
        let is_vertex = el.name == "vertex";
        let (slots, user, items) = plan_element(el)?;
        if items.is_empty() {
            continue;
        }
        // Every row takes at least one byte per item, so the loops below end with the data.
        let (min_row, available) = match big {
            Some(_) => {
                let size = |i: &Item| match i {
                    Item::Value(s) => s.ty.size(),
                    Item::List(l) => l.count.size(),
                };
                (items.iter().map(size).sum(), bytes.remaining())
            }
            None => (items.len(), body.len()),
        };
        check_fits(el.count, min_row, available)?;
        let mut skipped = Columns::default();
        let cols = if is_vertex {
            cloud = Columns::new(el.count, &slots, user);
            &mut cloud
        } else {
            &mut skipped
        };
        for i in 0..el.count {
            let mut text = tokens(&[]);
            if big.is_none() {
                text = tokens(next_row(&mut lines)?);
            }
            for it in &items {
                match (it, big) {
                    (Item::Value(s), Some(_)) => cols.set(i, *s, bytes.value(s.ty)?),
                    (Item::Value(s), None) => cols.set(i, *s, parse_token(&mut text, s.ty)?),
                    (Item::List(l), _) => {
                        let mut next = |ty| match big {
                            Some(_) => bytes.value(ty),
                            None => parse_token(&mut text, ty),
                        };
                        let n = l.count.to_count(next(l.count)?);
                        let n = n.ok_or_else(|| format_error("invalid list length"))?;
                        if faces && l.indices {
                            polygon.clear();
                            for _ in 0..n {
                                polygon.push(index(l.item, next(l.item)?)?);
                            }
                            fan(&polygon, &mut triangles)?;
                        } else if big.is_some() {
                            let len = n.checked_mul(l.item.size());
                            bytes.skip(len.ok_or_else(|| format_error("invalid list length"))?)?;
                        } else {
                            for _ in 0..n {
                                next(l.item)?;
                            }
                        }
                    }
                }
            }
            end_row(&mut text)?;
        }
    }
    // Data after the last element is ignored: the PLY description does not address trailing
    // data, PCL ignores it (ply_parser.cpp warns about extra ascii data and goes on) and some
    // exporters append a newline.
    Ok((cloud.into_cloud()?, triangles))
}

/// The slots of the scalar properties of `el`, its user columns and all its properties as
/// items; only the vertex element has destinations.
fn plan_element(el: &Element) -> Result<(Vec<Slot>, Vec<UserColumn>, Vec<Item>)> {
    let is_vertex = el.name == "vertex";
    let fields: Vec<_> = el
        .props
        .iter()
        .filter_map(|p| match p {
            Prop::Value(f) => Some(f.clone()),
            Prop::List(_) => None,
        })
        .collect();
    let (slots, user) = if is_vertex {
        plan(&fields, builtin)?
    } else {
        let skip = fields.iter().map(|f| Slot {
            ty: f.ty,
            dest: super::Dest::Skip,
        });
        (skip.collect(), Vec::new())
    };
    // plan gives one slot per scalar property, in order.
    let mut next = slots.iter().copied();
    let items: Vec<_> = el
        .props
        .iter()
        .filter_map(|p| match p {
            Prop::Value(_) => next.next().map(Item::Value),
            Prop::List(l) => Some(Item::List(*l)),
        })
        .collect();
    Ok((slots, user, items))
}

fn index(ty: Scalar, raw: u64) -> Result<u32> {
    if ty.is_float() {
        return Err(format_error("vertex indices must have an integer type"));
    }
    u32::try_from(ty.to_i64(raw))
        .map_err(|_| format_error(format!("vertex index {} is invalid", ty.to_i64(raw))))
}

/// Appends the triangle fan of `polygon`.
fn fan(polygon: &[u32], triangles: &mut Vec<u32>) -> Result<()> {
    if polygon.len() < 3 {
        return Err(format_error(format!(
            "a face has {} vertices, fewer than 3",
            polygon.len()
        )));
    }
    for w in polygon[1..].windows(2) {
        triangles.extend([polygon[0], w[0], w[1]]);
    }
    Ok(())
}

/// The mesh of a file's vertices and triangles, shared by the mesh readers; an index past the
/// vertices is a format error.
pub(super) fn mesh(vertices: PointCloud, triangles: Vec<u32>) -> Result<TriangleMesh> {
    if let Some(&i) = triangles.iter().find(|&&i| i as usize >= vertices.len()) {
        return Err(format_error(format!(
            "a face uses vertex {i} of {}",
            vertices.len()
        )));
    }
    TriangleMesh::new(vertices, triangles)
}

/// Writes `cloud` as PLY, binary little endian or ascii.
///
/// # Errors
/// [`crate::Error::Format`] for a batch of more than one cloud, or a user attribute whose
/// name is empty, contains whitespace, is one of the built-in property names or clashes with
/// another property; [`crate::Error::Io`] when writing fails.
pub fn write(w: impl Write, cloud: &PointCloud, encoding: Encoding) -> Result<()> {
    write_parts(w, cloud, None, encoding)
}

/// Writes `mesh` as PLY: its vertices as [`write()`] does, and its triangles as a `face`
/// element with a `vertex_indices` list of `uint`, as `Open3D` writes it. Face attributes
/// are not written.
///
/// # Errors
/// As [`write()`].
pub fn write_mesh(w: impl Write, mesh: &TriangleMesh, encoding: Encoding) -> Result<()> {
    write_parts(
        w,
        mesh.vertices(),
        Some(mesh.triangles().as_slice()?),
        encoding,
    )
}

fn write_parts(
    mut w: impl Write,
    cloud: &PointCloud,
    triangles: Option<&[u32]>,
    encoding: Encoding,
) -> Result<()> {
    let reserved = ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue"];
    let cols = columns(
        cloud,
        ["nx", "ny", "nz"],
        &["red", "green", "blue"],
        "label",
        &reserved,
    )?;
    let format = match encoding {
        Encoding::Binary => "binary_little_endian",
        Encoding::Ascii => "ascii",
    };
    let mut header = format!("ply\nformat {format} 1.0\nelement vertex {}\n", cloud.len());
    let mut names = BTreeSet::new();
    for c in &cols {
        let ty = match c.values {
            Values::I32(_) | Values::U32(_) => "int",
            Values::Color(_) => "uchar",
            Values::F32(_) | Values::PackedRgb(_) => "float",
        };
        let flat: Vec<String> = if c.count == 1 {
            vec![c.name.to_owned()]
        } else {
            (0..c.count).map(|k| format!("{}_{k}", c.name)).collect()
        };
        for name in flat {
            header.push_str(&["property ", ty, " ", &name, "\n"].concat());
            if !names.insert(name) {
                return Err(format_error(format!(
                    "attribute {:?} clashes with another property",
                    c.name
                )));
            }
        }
    }
    if let Some(triangles) = triangles {
        let faces = triangles.len() / 3;
        header.push_str("element face ");
        header.push_str(&faces.to_string());
        header.push_str("\nproperty list uchar uint vertex_indices\n");
    }
    header.push_str("end_header\n");
    w.write_all(header.as_bytes())?;
    write_body(&mut w, &cols, cloud.len(), encoding)?;
    let mut out = Vec::new();
    for t in triangles.unwrap_or_default().as_chunks::<3>().0 {
        match encoding {
            Encoding::Binary => {
                out.push(3);
                for i in t {
                    out.extend_from_slice(&i.to_le_bytes());
                }
            }
            Encoding::Ascii => {
                out.extend_from_slice(format!("3 {} {} {}\n", t[0], t[1], t[2]).as_bytes());
            }
        }
        if out.len() >= 1 << 16 {
            w.write_all(&out)?;
            out.clear();
        }
    }
    w.write_all(&out)?;
    w.flush()?;
    Ok(())
}

#[derive(Debug)]
enum Prop {
    Value(Field),
    List(List),
}

#[derive(Debug, Clone, Copy)]
struct List {
    count: Scalar,
    item: Scalar,
    /// Whether these are the vertex indices of a face.
    indices: bool,
}

#[derive(Debug)]
enum Item {
    Value(Slot),
    List(List),
}

#[derive(Debug)]
struct Element {
    name: String,
    count: usize,
    props: Vec<Prop>,
}

fn builtin(f: &Field) -> Option<Builtin> {
    Some(match f.name.as_str() {
        "x" => Builtin::Position(0),
        "y" => Builtin::Position(1),
        "z" => Builtin::Position(2),
        "nx" => Builtin::Normal(0),
        "ny" => Builtin::Normal(1),
        "nz" => Builtin::Normal(2),
        "red" => Builtin::Color(0),
        "green" => Builtin::Color(1),
        "blue" => Builtin::Color(2),
        "label" if !f.ty.is_float() && f.ty.size() <= 4 => Builtin::Label,
        _ => return None,
    })
}

fn scalar(name: &str) -> Result<Scalar> {
    Ok(match name {
        "char" | "int8" => Scalar::I8,
        "uchar" | "uint8" => Scalar::U8,
        "short" | "int16" => Scalar::I16,
        "ushort" | "uint16" => Scalar::U16,
        "int" | "int32" => Scalar::I32,
        "uint" | "uint32" => Scalar::U32,
        "float" | "float32" => Scalar::F32,
        "double" | "float64" => Scalar::F64,
        _ => return Err(format_error(format!("unknown PLY type {name:?}"))),
    })
}

/// The byte order (`None` for ascii) and the elements.
fn parse_header(lines: &[String]) -> Result<(Option<bool>, Vec<Element>)> {
    let Some((first, rest)) = lines.split_first() else {
        return Err(format_error("empty header"));
    };
    if first != "ply" {
        return Err(format_error("not a PLY file"));
    }
    let mut big = None;
    let mut elements: Vec<Element> = Vec::new();
    let no_element = || format_error("a property comes before any element");
    for line in rest {
        let words: Vec<&str> = line.split_ascii_whitespace().collect();
        match words.as_slice() {
            [] | ["comment" | "obj_info", ..] | ["end_header"] => {}
            ["format", format, "1.0"] if big.is_none() && elements.is_empty() => {
                big = Some(match *format {
                    "ascii" => None,
                    "binary_little_endian" => Some(false),
                    "binary_big_endian" => Some(true),
                    _ => return Err(format_error(format!("unknown PLY format {format:?}"))),
                });
            }
            ["element", name, count] if big.is_some() => elements.push(Element {
                name: (*name).to_owned(),
                count: count
                    .parse()
                    .map_err(|_| format_error(format!("invalid element count {count:?}")))?,
                props: Vec::new(),
            }),
            ["property", "list", count, item, name] => {
                let count = scalar(count)?;
                if count.is_float() {
                    return Err(format_error("a list length must be an integer type"));
                }
                let item = scalar(item)?;
                let el = elements.last_mut().ok_or_else(no_element)?;
                let indices =
                    el.name == "face" && matches!(*name, "vertex_indices" | "vertex_index");
                el.props.push(Prop::List(List {
                    count,
                    item,
                    indices,
                }));
            }
            ["property", ty, name] => {
                let field = Field {
                    name: (*name).to_owned(),
                    ty: scalar(ty)?,
                    count: 1,
                };
                elements
                    .last_mut()
                    .ok_or_else(no_element)?
                    .props
                    .push(Prop::Value(field));
            }
            _ => return Err(format_error(format!("unexpected PLY header line {line:?}"))),
        }
    }
    let big = big.ok_or_else(|| format_error("the PLY header has no format line"))?;
    Ok((big, elements))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Attribute, Buffer, Error};
    use crate::io::tests::{fuzz, sample};

    fn write_vec(pc: &PointCloud, encoding: Encoding) -> Vec<u8> {
        let mut out = Vec::new();
        write(&mut out, pc, encoding).unwrap();
        out
    }

    fn f32s(pc: &PointCloud, name: &str) -> Vec<f32> {
        match pc.attribute(name) {
            Some(Attribute::F32(b)) => b.as_slice().unwrap().to_vec(),
            other => panic!("{name}: {other:?}"),
        }
    }

    fn i32s(pc: &PointCloud, name: &str) -> Vec<i32> {
        match pc.attribute(name) {
            Some(Attribute::I32(b)) => b.as_slice().unwrap().to_vec(),
            other => panic!("{name}: {other:?}"),
        }
    }

    #[test]
    fn round_trips_binary_and_ascii() {
        let pc = sample(300);
        for encoding in [Encoding::Binary, Encoding::Ascii] {
            assert_eq!(
                read(&write_vec(&pc, encoding)[..]).unwrap(),
                pc,
                "{encoding:?}"
            );
        }
        let empty = PointCloud::new(vec![]).unwrap();
        assert_eq!(
            read(&write_vec(&empty, Encoding::Binary)[..]).unwrap(),
            empty
        );
    }

    #[test]
    fn writes_open3d_compatible_header() {
        let out = write_vec(&sample(1), Encoding::Ascii);
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with(
            "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
             property float z\nproperty float nx\nproperty float ny\nproperty float nz\n\
             property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int label\n\
             property int ids\nproperty float intensity\nend_header\n"
        ));
    }

    /// The header of a big-endian file with doubles, short colors, a face list and a user
    /// property, as other tools write them.
    const BE_HEADER: &str = "ply\r\nformat binary_big_endian 1.0\r\ncomment made by hand\r\n\
        element vertex 2\r\nproperty double x\r\nproperty double y\r\nproperty double z\r\n\
        property list uchar int extra\r\nproperty ushort red\r\nproperty ushort green\r\n\
        property ushort blue\r\nproperty uint label\r\nproperty char quality\r\n\
        element face 1\r\nproperty list uchar uint vertex_indices\r\nend_header\r\n";

    fn big_endian_file() -> Vec<u8> {
        let mut out = BE_HEADER.as_bytes().to_vec();
        for (i, p) in [[1.5_f64, -2.0, 3.25], [0.0, 1e-3, -7.0]]
            .iter()
            .enumerate()
        {
            for v in p {
                out.extend_from_slice(&v.to_be_bytes());
            }
            out.push(1);
            out.extend_from_slice(&9_i32.to_be_bytes());
            for c in [0_u16, 65535, 13107] {
                out.extend_from_slice(&c.to_be_bytes());
            }
            out.extend_from_slice(&(u32::MAX - u32::try_from(i).unwrap()).to_be_bytes());
            out.push((-3_i8).cast_unsigned());
        }
        out.push(3);
        for v in [0_u32, 1, 0] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out
    }

    #[test]
    fn reads_big_endian_with_lists_and_faces() {
        let pc = read(&big_endian_file()[..]).unwrap();
        assert_eq!(
            pc.positions().as_slice().unwrap(),
            &[1.5, -2.0, 3.25, 0.0, 1e-3, -7.0]
        );
        assert_eq!(
            f32s(&pc, PointCloud::COLORS),
            [0.0, 1.0, 0.2, 0.0, 1.0, 0.2]
        );
        assert_eq!(i32s(&pc, PointCloud::LABELS), [-1, -2]);
        assert_eq!(i32s(&pc, "quality"), [-3, -3]);
        assert_eq!(pc.attributes().count(), 3);
    }

    #[test]
    fn reads_ascii_from_other_tools() {
        let file = "ply\nformat ascii 1.0\nobj_info x\nelement vertex 2\nproperty float x\n\
            property float y\nproperty float z\nproperty float nx\nproperty float ny\n\
            property float nz\nproperty float red\nproperty float green\nproperty float blue\n\
            property float label\nelement face 1\nproperty list uchar int vertex_indices\n\
            end_header\n1 2 3 0 0 1 0.5 0.25 1 7.5\nnan -inf 1e3 1 0 0 0 0 0 -1\n3 0 1 1\n";
        let pc = read(file.as_bytes()).unwrap();
        let pos = pc.positions().as_slice().unwrap();
        assert_eq!(pos[..3], [1.0, 2.0, 3.0]);
        assert!(pos[3].is_nan());
        assert_eq!(pos[4..], [f32::NEG_INFINITY, 1000.0]);
        assert_eq!(
            f32s(&pc, PointCloud::NORMALS),
            [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            f32s(&pc, PointCloud::COLORS),
            [0.5, 0.25, 1.0, 0.0, 0.0, 0.0]
        );
        // A float label is no built-in label; it stays a user attribute and writes back.
        assert_eq!(f32s(&pc, "label"), [7.5, -1.0]);
        let back = read(&write_vec(&pc, Encoding::Binary)[..]).unwrap();
        assert_eq!(f32s(&back, "label"), [7.5, -1.0]);
    }

    #[test]
    fn rejects_malformed_files() {
        let good = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n\
            property float y\nproperty float z\nend_header\n1 2 3\n";
        assert!(read(good.as_bytes()).is_ok());
        let bad = [
            ("not ply", good.replace("ply\n", "plx\n")),
            ("no format", good.replace("format ascii 1.0\n", "")),
            ("version", good.replace("1.0", "2.0")),
            ("format", good.replace("ascii", "binary_middle_endian")),
            ("type", good.replace("float y", "float128 y")),
            ("no y", good.replace("property float y\n", "")),
            ("twice", good.replace("float y", "float x")),
            ("count", good.replace("vertex 1", "vertex 2")),
            ("count text", good.replace("vertex 1", "vertex -1")),
            ("extra", good.replace("1 2 3", "1 2 3 4")),
            ("value", good.replace("1 2 3", "1 2 x")),
            ("keyword", good.replace("end_header", "foo\nend_header")),
            (
                "property first",
                good.replace("element vertex 1\n", "")
                    .replace("end_header", "element vertex 1\nend_header"),
            ),
            ("no vertex", good.replace("vertex", "point")),
            ("no end", good.replace("end_header\n1 2 3\n", "")),
            (
                "partial normals",
                good.replace(
                    "end_header\n1 2 3",
                    "property float nx\nend_header\n1 2 3 0",
                ),
            ),
            (
                "float list length",
                good.replace(
                    "end_header\n1 2 3",
                    "property list float int l\nend_header\n1 2 3 0",
                ),
            ),
            (
                "negative list",
                good.replace(
                    "end_header\n1 2 3",
                    "property list char int l\nend_header\n1 2 3 -1",
                ),
            ),
        ];
        for (what, file) in bad {
            assert!(
                matches!(read(file.as_bytes()), Err(Error::Format(_))),
                "{what}"
            );
        }
        let mut binary = big_endian_file();
        binary.pop();
        assert!(
            matches!(read(&binary[..]), Err(Error::Format(_))),
            "truncated"
        );
        binary.extend_from_slice(&[0, 0]);
        assert_eq!(
            read(&binary[..]).unwrap(),
            read(&big_endian_file()[..]).unwrap(),
            "trailing"
        );
    }

    #[test]
    fn ignores_bytes_after_binary_data() {
        let garbage: Vec<u8> = (0..=255).cycle().take(4096).collect();
        for file in [write_vec(&sample(20), Encoding::Binary), big_endian_file()] {
            let expected = read(&file[..]).unwrap();
            for tail in [&b"\n"[..], &garbage] {
                let long = [&file[..], tail].concat();
                assert_eq!(read(&long[..]).unwrap(), expected, "{}", tail.len());
            }
        }
    }

    #[test]
    fn ignores_data_after_ascii_elements() {
        let file = String::from_utf8(write_vec(&sample(20), Encoding::Ascii)).unwrap();
        let expected = read(file.as_bytes()).unwrap();
        let last = file.lines().last().unwrap();
        for tail in [&format!("{last}\n")[..], "garbage \u{1} text", "\n\n  \n"] {
            let long = file.clone() + tail;
            assert_eq!(read(long.as_bytes()).unwrap(), expected, "{tail:?}");
        }
        let two = "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\n\
            property float y\nproperty float z\nend_header\n";
        // CRLF, blank lines, list lengths per row and a last row without newline.
        let with_list = two.replace("end_header", "property list uchar int l\nend_header");
        let pc = read(format!("{with_list}1 2 3 2 7 8\r\n\r\n \t\n4 5 6 0").as_bytes()).unwrap();
        assert_eq!(
            pc.positions().as_slice().unwrap(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        // One row per line, as in PCL: a row split across lines is malformed.
        for (rows, msg) in [
            ("1 2 3\n", "the data ends early"),
            (
                "1 2\n3 4 5 6\n",
                "a row holds fewer values than the header says",
            ),
            (
                "1 2 3 4\n5 6\n",
                "a row holds more values than the header says",
            ),
            ("1 2 3\n4 5 x\n7 8 9\n", "\"x\" is not a valid F32 value"),
        ] {
            match read(format!("{two}{rows}").as_bytes()) {
                Err(Error::Format(m)) => assert_eq!(m, msg, "{rows:?}"),
                other => panic!("{rows:?}: {other:?}"),
            }
        }
    }

    #[test]
    fn reads_integer_properties_written_as_floats() {
        let file = |label: &str, red: &str| {
            format!(
                "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n\
                property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n\
                property int label\nelement face 1\nproperty list uchar int vertex_indices\n\
                end_header\n1 2 3 {red} 0 0 {label}\n3.0 0 1.0 2\n"
            )
        };
        let pc = read(file("-7.0", "255.0").as_bytes()).unwrap();
        assert_eq!(i32s(&pc, PointCloud::LABELS), [-7]);
        assert_eq!(f32s(&pc, PointCloud::COLORS), [1.0, 0.0, 0.0]);
        assert_eq!(read(file("-0", "-0").as_bytes()).unwrap().len(), 1);
        for (label, red) in [("1.5", "0"), ("0", "256.0"), ("0", "-1.0"), ("0", "0.5")] {
            assert!(
                matches!(read(file(label, red).as_bytes()), Err(Error::Format(_))),
                "{label} {red}"
            );
        }
    }

    #[test]
    fn absurd_counts_fail_before_allocating() {
        for format in ["ascii", "binary_little_endian"] {
            let file = format!(
                "ply\nformat {format} 1.0\nelement vertex 1000000000000\nproperty float x\n\
                 property float y\nproperty float z\nend_header\n1 2 3\n"
            );
            assert!(
                matches!(read(file.as_bytes()), Err(Error::Format(_))),
                "{format}"
            );
        }
        // Empty rows of an element without properties take no time, however many there are.
        let file = "ply\nformat binary_little_endian 1.0\nelement empty 1000000000000000\n\
            element vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
        assert_eq!(read(file.as_bytes()).unwrap().len(), 0);
        let list = "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\n\
            property float y\nproperty float z\nproperty list int int l\nend_header\n";
        let mut data = list.as_bytes().to_vec();
        data.extend_from_slice(&[0; 12]);
        data.extend_from_slice(&i32::MAX.to_le_bytes());
        assert!(matches!(read(&data[..]), Err(Error::Format(_))));
    }

    #[test]
    fn refuses_unwritable_clouds() {
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        assert!(write(Vec::new(), &batch, Encoding::Binary).is_err());
        let with = |name: &str, attr: Attribute| {
            let mut pc = PointCloud::new(vec![0.0; 3]).unwrap();
            pc.set_attribute(name, attr).unwrap();
            write(Vec::new(), &pc, Encoding::Binary)
        };
        let one = || Attribute::F32(Buffer::new(vec![0.0], vec![1]).unwrap());
        for name in ["nx", "has space", "", "red"] {
            assert!(
                matches!(with(name, one()), Err(Error::Format(_))),
                "{name:?}"
            );
        }
        let int = Attribute::I32(Buffer::new(vec![0], vec![1]).unwrap());
        assert!(with("label", int).is_err());
        let empty = Attribute::F32(Buffer::new(vec![], vec![1, 0]).unwrap());
        assert!(with("e", empty).is_err());
        let mut pc = PointCloud::new(vec![0.0; 3]).unwrap();
        pc.set_attribute(
            "v",
            Attribute::F32(Buffer::new(vec![0.0; 2], vec![1, 2]).unwrap()),
        )
        .unwrap();
        pc.set_attribute("v_1", one()).unwrap();
        assert!(write(Vec::new(), &pc, Encoding::Binary).is_err());
    }

    #[test]
    fn flattens_wide_attributes() {
        let mut pc = PointCloud::new(vec![0.0; 3]).unwrap();
        let cov = Attribute::F32(
            Buffer::new(
                (0..9_u8).map(f32::from).map(|v| v * 0.5).collect(),
                vec![1, 3, 3],
            )
            .unwrap(),
        );
        pc.set_attribute(PointCloud::COVARIANCES, cov).unwrap();
        let back = read(&write_vec(&pc, Encoding::Ascii)[..]).unwrap();
        assert_eq!(f32s(&back, "covariances_0"), [0.0]);
        assert_eq!(f32s(&back, "covariances_8"), [4.0]);
    }

    #[test]
    fn survives_random_corruption() {
        let pc = sample(20);
        fuzz(&write_vec(&pc, Encoding::Binary), |d| read(d));
        fuzz(&write_vec(&pc, Encoding::Ascii), |d| read(d));
        fuzz(&big_endian_file(), |d| read(d));
    }

    fn mesh_vec(m: &TriangleMesh, encoding: Encoding) -> Vec<u8> {
        let mut out = Vec::new();
        write_mesh(&mut out, m, encoding).unwrap();
        out
    }

    #[test]
    fn meshes_round_trip_with_face_lists() {
        let mut m = crate::mesh::tests::cube(2.0);
        m.compute_vertex_normals();
        for encoding in [Encoding::Binary, Encoding::Ascii] {
            let out = mesh_vec(&m, encoding);
            assert_eq!(read_mesh(&out[..]).unwrap(), m, "{encoding:?}");
            // read keeps giving the vertices.
            assert_eq!(&read(&out[..]).unwrap(), m.vertices());
        }
        let text = String::from_utf8(mesh_vec(&m, Encoding::Ascii)).unwrap();
        assert!(
            text.contains("element face 12\nproperty list uchar uint vertex_indices\nend_header\n")
        );
        assert!(text.ends_with("\n3 3 7 5\n"));
        let empty = TriangleMesh::new(PointCloud::new(vec![]).unwrap(), vec![]).unwrap();
        assert_eq!(
            read_mesh(&mesh_vec(&empty, Encoding::Binary)[..]).unwrap(),
            empty
        );
    }

    #[test]
    fn reads_polygons_as_fans_and_skips_other_face_properties() {
        let file = "ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\n\
            property float z\nelement face 2\nproperty float quality\n\
            property list char short vertex_index\nproperty list uchar float uv\n\
            element edge 1\nproperty int a\nend_header\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n0 0 1\n\
            0.5 4 0 1 2 3 2 0.1 0.2\n1.5 3 4 1 0 0\n7\n";
        let m = read_mesh(file.as_bytes()).unwrap();
        assert_eq!(
            m.triangles().as_slice().unwrap(),
            &[0, 1, 2, 0, 2, 3, 4, 1, 0]
        );
        assert_eq!(m.face_attributes().count(), 0);
        let m = read_mesh(&big_endian_file()[..]).unwrap();
        assert_eq!(m.triangles().as_slice().unwrap(), &[0, 1, 0]);
        // A PLY point cloud is a mesh without triangles.
        let cloud = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n\
            property float y\nproperty float z\nend_header\n1 2 3\n";
        assert_eq!(read_mesh(cloud.as_bytes()).unwrap().num_faces(), 0);
    }

    #[test]
    fn rejects_malformed_faces() {
        let good = "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n\
            property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n\
            0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        assert!(read_mesh(good.as_bytes()).is_ok());
        let bad = [
            ("two corners", good.replace("3 0 1 2", "2 0 1")),
            ("past the vertices", good.replace("3 0 1 2", "3 0 1 3")),
            ("negative", good.replace("3 0 1 2", "3 0 -1 2")),
            ("short", good.replace("3 0 1 2", "3 0 1")),
            ("float type", good.replace("uchar int", "uchar float")),
            ("no indices", good.replace("vertex_indices", "corners")),
        ];
        for (what, file) in &bad {
            assert!(
                matches!(read_mesh(file.as_bytes()), Err(Error::Format(_))),
                "{what}"
            );
        }
        // Reading the vertices does not look at the faces, as before meshes.
        assert!(read(bad[1].1.as_bytes()).is_ok());
        assert!(read(bad[5].1.as_bytes()).is_ok());
        let mut big = mesh_vec(&crate::mesh::tests::cube(1.0), Encoding::Binary);
        let at = big.len() - 4;
        big[at..].copy_from_slice(&9_u32.to_le_bytes());
        assert!(matches!(read_mesh(&big[..]), Err(Error::Format(_))));
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        let batch = TriangleMesh::batched(batch, vec![], vec![0, 0, 0]).unwrap();
        assert!(write_mesh(Vec::new(), &batch, Encoding::Binary).is_err());
    }

    #[test]
    fn meshes_survive_random_corruption() {
        let m = crate::mesh::tests::cube(1.0);
        fuzz(&mesh_vec(&m, Encoding::Binary), |d| read_mesh(d));
        fuzz(&mesh_vec(&m, Encoding::Ascii), |d| read_mesh(d));
    }
}
