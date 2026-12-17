//! Wavefront OBJ: vertex positions, colors and normals, and polygonal faces.
//!
//! Reading takes the statements `v x y z`, `v x y z w` (the weight `w` of rational curves is
//! ignored), `v x y z r g b` (vertex colors, a common extension: all vertices or none),
//! `vn` and `f` with the corner forms `v`, `v/vt`, `v//vn` and `v/vt/vn`, 1-based or
//! negative (relative to the end) indices.
//! Polygons are split into triangle fans `(v0, v1, v2), (v0, v2, v3), ...`.
//! OBJ gives normals per face corner, raum per vertex: a vertex used with different normals
//! is copied once per further normal (appended after the vertices of the file), so no
//! normal is lost.
//! Texture coordinates are checked but not kept, as raum has no texture model, and
//! materials (`mtllib`, `usemtl`) are ignored: they live in separate files that a reader of
//! untrusted input should not open by a path named in that input, and they need texture
//! coordinates and images to mean anything.
//! Groups, objects, smoothing groups, lines, points, curves and surfaces are ignored too.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{Read, Write};

use super::format_error;
use crate::core::{Attribute, Buffer, Error, PointCloud, Result};
use crate::mesh::TriangleMesh;

#[derive(Debug, Default)]
struct Obj {
    positions: Vec<f32>,
    colors: Vec<f32>,
    normals: Vec<f32>,
    texcoords: usize,
    /// The triangle corners as (vertex, normal) indices, both 0-based.
    corners: Vec<(usize, Option<usize>)>,
}

/// Reads an OBJ file.
///
/// # Errors
/// [`Error::Format`] when a statement this reader takes holds an invalid number or the wrong
/// number of values, a face has fewer than 3 corners, an index is 0, invalid or past the
/// values it refers to, some vertices have colors and others not, or some face corners
/// have normals and others not; [`Error::Io`] when reading fails.
pub fn read(mut r: impl Read) -> Result<TriangleMesh> {
    // Grows with the bytes actually read.
    let mut data = Vec::new();
    r.read_to_end(&mut data)?;
    let mut obj = Obj::default();
    let mut colored = None;
    let mut polygon = Vec::new();
    for (line, row) in data.split(|&b| b == b'\n').enumerate() {
        let at = |msg: &str| format_error(format!("{msg} on OBJ line {}", line + 1));
        let row = row.split(|&b| b == b'#').next().unwrap_or_default();
        let mut words = super::tokens(row);
        // Only the statements read here need UTF-8; names elsewhere may be in any encoding.
        let Some(keyword @ (b"v" | b"vn" | b"vt" | b"f")) = words.next() else {
            continue;
        };
        let words = words
            .map(|w| std::str::from_utf8(w).map_err(|_| at("invalid UTF-8")))
            .collect::<Result<Vec<&str>>>()?;
        let floats = || -> Result<Vec<f32>> {
            words
                .iter()
                .map(|w| w.parse().map_err(|_| at(&format!("{w:?} is not a number"))))
                .collect()
        };
        match keyword {
            b"v" => {
                let v = floats()?;
                let has_color = match v.len() {
                    3 | 4 => false,
                    6 => true,
                    _ => return Err(at("a vertex needs 3, 4 or 6 values")),
                };
                if *colored.get_or_insert(has_color) != has_color {
                    return Err(at("some vertices have colors and others not"));
                }
                obj.positions.extend_from_slice(&v[..3]);
                if has_color {
                    obj.colors.extend_from_slice(&v[3..]);
                }
            }
            b"vn" => {
                let v = floats()?;
                if v.len() != 3 {
                    return Err(at("a normal needs 3 values"));
                }
                obj.normals.extend(v);
            }
            b"vt" => {
                if !(1..=3).contains(&words.len()) {
                    return Err(at("a texture coordinate needs 1 to 3 values"));
                }
                floats()?;
                obj.texcoords += 1;
            }
            b"f" => {
                polygon.clear();
                for w in &words {
                    polygon.push(corner(&obj, w).map_err(|e| at(&e))?);
                }
                if polygon.len() < 3 {
                    return Err(at("a face needs 3 corners"));
                }
                for k in 1..polygon.len() - 1 {
                    obj.corners.extend([polygon[0], polygon[k], polygon[k + 1]]);
                }
            }
            _ => {}
        }
    }
    into_mesh(obj)
}

/// The (vertex, normal) indices of the face corner `word`, checking texture coordinates.
fn corner(obj: &Obj, word: &str) -> std::result::Result<(usize, Option<usize>), String> {
    let resolve = |s: &str, count: usize| -> std::result::Result<usize, String> {
        let i: i64 = s.parse().map_err(|_| format!("{s:?} is not an index"))?;
        let i = match i {
            1.. => usize::try_from(i - 1).ok(),
            ..0 => usize::try_from(i.unsigned_abs())
                .ok()
                .and_then(|back| count.checked_sub(back)),
            0 => None,
        };
        i.filter(|&i| i < count)
            .ok_or_else(|| format!("index {s} is past the {count} values before it"))
    };
    let mut parts = word.split('/');
    let v = resolve(parts.next().unwrap_or_default(), obj.positions.len() / 3)?;
    let (vt, vn) = (parts.next(), parts.next());
    if parts.next().is_some() {
        return Err(format!("{word:?} is not a face corner"));
    }
    if let Some(t) = vt.filter(|t| !t.is_empty() || vn.is_none()) {
        resolve(t, obj.texcoords)?;
    }
    let n = vn.map(|n| resolve(n, obj.normals.len() / 3)).transpose()?;
    Ok((v, n))
}

fn into_mesh(mut obj: Obj) -> Result<TriangleMesh> {
    let with_normals = obj.corners.iter().filter(|c| c.1.is_some()).count();
    if with_normals != 0 && with_normals != obj.corners.len() {
        return Err(format_error(
            "some face corners have normals and others not",
        ));
    }
    let n = obj.positions.len() / 3;
    let mut triangles = Vec::with_capacity(obj.corners.len());
    let mut vertex_normals = Vec::new();
    if with_normals == 0 {
        for &(v, _) in &obj.corners {
            triangles.push(index(v)?);
        }
    } else {
        // The normal of each vertex, then one copy of a vertex per further normal.
        let mut assigned: Vec<Option<[u32; 3]>> = vec![None; n];
        let mut copies: HashMap<(usize, [u32; 3]), usize> = HashMap::new();
        for &(v, normal) in &obj.corners {
            let k = 3 * normal.unwrap_or_default();
            // Adding 0.0 turns -0.0 into 0.0, so that equal normals compare equal.
            let bits = [0, 1, 2].map(|j| (obj.normals[k + j] + 0.0).to_bits());
            let i = match assigned[v] {
                None => {
                    assigned[v] = Some(bits);
                    v
                }
                Some(b) if b == bits => v,
                Some(_) => *copies.entry((v, bits)).or_insert_with(|| {
                    let copy = obj.positions.len() / 3;
                    obj.positions.extend_from_within(3 * v..3 * v + 3);
                    if !obj.colors.is_empty() {
                        obj.colors.extend_from_within(3 * v..3 * v + 3);
                    }
                    assigned.push(Some(bits));
                    copy
                }),
            };
            triangles.push(index(i)?);
        }
        vertex_normals = assigned
            .iter()
            .flat_map(|b| b.unwrap_or_default().map(f32::from_bits))
            .collect();
    }
    let rows = obj.positions.len() / 3;
    let mut vertices = PointCloud::new(obj.positions)?;
    for (name, values) in [
        (PointCloud::COLORS, obj.colors),
        (PointCloud::NORMALS, vertex_normals),
    ] {
        if !values.is_empty() {
            vertices.set_attribute(name, Attribute::F32(Buffer::new(values, vec![rows, 3])?))?;
        }
    }
    super::ply::mesh(vertices, triangles)
}

fn index(i: usize) -> Result<u32> {
    u32::try_from(i).map_err(|_| format_error("more than u32::MAX vertices"))
}

/// Writes `mesh` as OBJ: `v` lines with colors when the vertices have
/// [`PointCloud::COLORS`], `vn` lines for the vertex [`PointCloud::NORMALS`], and one `f`
/// line per triangle. Other attributes are not written: OBJ has no place for them.
///
/// # Errors
/// [`Error::Format`] for a batch of more than one mesh; [`Error::Io`] when writing fails.
pub fn write(mut w: impl Write, mesh: &TriangleMesh) -> Result<()> {
    if mesh.batch_size() != 1 {
        return Err(Error::Format(
            "a file holds one mesh; write each mesh of the batch separately".into(),
        ));
    }
    let verts = mesh.vertices();
    let f32s = |name| match verts.attribute(name) {
        Some(Attribute::F32(b)) => b.as_slice().ok(),
        _ => None,
    };
    let (colors, normals) = (f32s(PointCloud::COLORS), f32s(PointCloud::NORMALS));
    let pos = verts.positions().as_slice()?;
    let mut out = String::from("# written by raum\n");
    // Writing to a String cannot fail.
    for i in 0..verts.len() {
        let _ = write!(
            out,
            "v {} {} {}",
            pos[3 * i],
            pos[3 * i + 1],
            pos[3 * i + 2]
        );
        if let Some(col) = colors {
            let _ = write!(out, " {} {} {}", col[3 * i], col[3 * i + 1], col[3 * i + 2]);
        }
        out.push('\n');
        if let Some(nrm) = normals {
            let _ = writeln!(
                out,
                "vn {} {} {}",
                nrm[3 * i],
                nrm[3 * i + 1],
                nrm[3 * i + 2]
            );
        }
        flush(&mut w, &mut out)?;
    }
    for tri in mesh.triangles().as_slice()?.as_chunks::<3>().0 {
        let [a, b, c] = tri.map(|i| u64::from(i) + 1);
        let _ = if normals.is_some() {
            writeln!(out, "f {a}//{a} {b}//{b} {c}//{c}")
        } else {
            writeln!(out, "f {a} {b} {c}")
        };
        flush(&mut w, &mut out)?;
    }
    w.write_all(out.as_bytes())?;
    w.flush()?;
    Ok(())
}

fn flush(w: &mut impl Write, out: &mut String) -> Result<()> {
    if out.len() >= 1 << 16 {
        w.write_all(out.as_bytes())?;
        out.clear();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::tests::fuzz;
    use crate::mesh::tests::cube;

    fn obj(m: &TriangleMesh) -> Vec<u8> {
        let mut out = Vec::new();
        write(&mut out, m).unwrap();
        out
    }

    fn f32s<'a>(m: &'a TriangleMesh, name: &str) -> &'a [f32] {
        match m.vertices().attribute(name) {
            Some(Attribute::F32(b)) => b.as_slice().unwrap(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn round_trips_positions_colors_normals_and_faces() {
        let mut m = cube(2.0);
        assert_eq!(read(&obj(&m)[..]).unwrap(), m);
        m.compute_vertex_normals();
        let colors = (0..24_u8).map(|c| f32::from(c) / 23.0).collect();
        m.set_vertex_attribute(
            PointCloud::COLORS,
            Attribute::F32(Buffer::new(colors, vec![8, 3]).unwrap()),
        )
        .unwrap();
        let out = obj(&m);
        assert_eq!(read(&out[..]).unwrap(), m);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("\nv 2 0 0 0.13043478 0.17391305 0.2173913\nvn "));
        assert!(text.ends_with("\nf 4//4 8//8 6//6\n"));
        let empty = TriangleMesh::new(PointCloud::new(vec![]).unwrap(), vec![]).unwrap();
        assert_eq!(read(&obj(&empty)[..]).unwrap(), empty);
    }

    #[test]
    fn reads_files_from_other_tools() {
        let file = "# made by hand\r\nmtllib parts.mtl\r\no part\r\nv 0 0 0 1\r\nv 1 0 0\r\n\
            v 1 1 0 # corner\r\nv 0 1 0\r\nvt 0 0\r\nvt 1 0\r\nvt 1 1\r\nusemtl red\r\ns off\r\n\
            g side\r\nf 1/1 2/2 3/3 4/3\r\nl 1 2\r\nv 0 0 1\r\nf -1 -4 -5\r\n";
        let m = read(file.as_bytes()).unwrap();
        assert_eq!(
            m.triangles().as_slice().unwrap(),
            &[0, 1, 2, 0, 2, 3, 4, 1, 0]
        );
        assert_eq!(m.vertices().len(), 5);
        assert_eq!(m.vertices().attributes().count(), 0);
    }

    #[test]
    fn vertices_with_several_normals_are_copied() {
        let file = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nvn 1 0 0\nvn -0 0 1\n\
            f 1//1 2//1 3//1\nf 1//2 3//2 4//2\nf 2//3 3//1 1//2\n";
        let m = read(file.as_bytes()).unwrap();
        // Vertices 0 and 2 are copied for the second normal; -0 equals 0, so normal 3 is 1.
        assert_eq!(
            m.triangles().as_slice().unwrap(),
            &[0, 1, 2, 4, 5, 3, 1, 2, 4]
        );
        assert_eq!(
            m.vertices().positions().as_slice().unwrap(),
            &[
                0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0., 0., 0., 1., 1., 0.
            ]
        );
        let n = f32s(&m, PointCloud::NORMALS);
        assert_eq!(
            n,
            &[
                0., 0., 1., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0., 1., 0., 0.
            ]
        );
    }

    #[test]
    fn rejects_malformed_files() {
        let good = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nvt 0 0\nf 1/1/1 2/1/1 3/1/1\n";
        assert!(read(good.as_bytes()).is_ok());
        let bad = [
            ("index 0", good.replace("f 1/1/1", "f 0/1/1")),
            ("past", good.replace("f 1/1/1", "f 4/1/1")),
            ("relative past", good.replace("f 1/1/1", "f -4/1/1")),
            ("normal past", good.replace("f 1/1/1", "f 1/1/2")),
            ("texcoord past", good.replace("f 1/1/1", "f 1/2/1")),
            ("empty texcoord", good.replace("f 1/1/1", "f 1/")),
            ("extra slash", good.replace("f 1/1/1", "f 1/1/1/1")),
            ("two corners", good.replace(" 3/1/1", "")),
            ("not an index", good.replace("f 1/1/1", "f a/1/1")),
            ("vertex values", good.replace("v 1 0 0", "v 1 0")),
            ("vertex number", good.replace("v 1 0 0", "v 1 0 x")),
            ("normal values", good.replace("vn 0 0 1", "vn 0 1")),
            ("texcoord values", good.replace("vt 0 0", "vt")),
            ("mixed colors", good.replace("v 1 0 0", "v 1 0 0 1 1 1")),
            ("mixed normals", good.replace("f 1/1/1", "f 1/1")),
        ];
        for (what, file) in &bad {
            assert!(
                matches!(read(file.as_bytes()), Err(Error::Format(_))),
                "{what}"
            );
        }
        let latin1 = [good.as_bytes(), b"g caf\xe9\n"].concat();
        assert!(read(&latin1[..]).is_ok());
        let utf8 = [good.as_bytes(), b"v 0 0 \xe9\n"].concat();
        assert!(matches!(read(&utf8[..]), Err(Error::Format(_))));
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        let batch = TriangleMesh::batched(batch, vec![], vec![0, 0, 0]).unwrap();
        assert!(write(Vec::new(), &batch).is_err());
    }

    #[test]
    fn survives_random_corruption() {
        let mut m = cube(1.0);
        m.compute_vertex_normals();
        fuzz(&obj(&m), |d| read(d));
        fuzz(
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/1 3/1\nf -3 -2 -1\n",
            |d| read(d),
        );
    }
}
