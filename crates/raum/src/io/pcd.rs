//! PCD: ascii, binary and `binary_compressed`; see [`crate::io`] for the attribute mapping.

use std::collections::BTreeMap;
use std::io::{Read, Write};

use super::{
    Builtin, Bytes, Columns, Encoding, Field, Scalar, Values, check_fits, columns, end_row,
    format_error, next_row, parse_token, plan, rows, split_header, tokens, write_body,
};
use crate::core::{PointCloud, Result};

/// Far above PCL's widest descriptors (SHOT has 352 values), far below an allocation risk.
const MAX_VALUES_PER_POINT: usize = 1 << 16;

/// The largest LZF expansion: a 3-byte back reference yields 264 bytes.
const MAX_LZF_RATIO: usize = 88;

/// Reads a PCD file.
///
/// # Errors
/// [`crate::Error::Format`] when the header is malformed, uses unknown types, has no `x`,
/// `y` and `z` fields or point counts that disagree, when the data is shorter than the header
/// says, an ascii row holds more or fewer values than the fields, or the data holds invalid
/// values or corrupt compressed data; [`crate::Error::Io`] when reading fails. Data after the
/// points is ignored.
pub fn read(r: impl Read) -> Result<PointCloud> {
    let (lines, body) = split_header(r, |l| l.split_ascii_whitespace().next() == Some("DATA"))?;
    let header = Header::parse(&lines)?;
    let n = header.points;
    let (slots, user) = plan(&header.fields, builtin)?;
    let stride: usize = header.fields.iter().map(|f| f.ty.size() * f.count).sum();
    let data = header.data.as_str();
    let rows = match data {
        "ascii" => {
            check_fits(n, slots.len(), body.len())?;
            let mut cols = Columns::new(n, &slots, user);
            // Lines after the points are ignored, as PCL's readBodyASCII does; the PCD format
            // page does not address trailing data.
            let mut lines = rows(&body);
            for i in 0..n {
                let mut text = tokens(next_row(&mut lines)?);
                for s in &slots {
                    cols.set(i, *s, parse_token(&mut text, s.ty)?);
                }
                end_row(&mut text)?;
            }
            return cols.into_cloud();
        }
        "binary" => body,
        "binary_compressed" => decompress(&body, &header.fields, n, stride)?,
        _ => return Err(format_error(format!("unknown PCD data kind {data:?}"))),
    };
    // Bytes after the points are ignored: the PCD format page does not address trailing data,
    // PCL ignores it and some exporters append a newline.
    check_fits(n, stride, rows.len())?;
    let mut cols = Columns::new(n, &slots, user);
    let mut bytes = Bytes {
        data: &rows,
        pos: 0,
        big: false,
    };
    for i in 0..n {
        for s in &slots {
            cols.set(i, *s, bytes.value(s.ty)?);
        }
    }
    cols.into_cloud()
}

/// Writes `cloud` as PCD 0.7, binary or ascii.
///
/// # Errors
/// [`crate::Error::Format`] for a batch of more than one cloud, or a user attribute whose
/// name is empty, contains whitespace or is one of the built-in field names;
/// [`crate::Error::Io`] when writing fails.
pub fn write(mut w: impl Write, cloud: &PointCloud, encoding: Encoding) -> Result<()> {
    let normals = ["normal_x", "normal_y", "normal_z"];
    let reserved = [
        "x", "y", "z", normals[0], normals[1], normals[2], "rgb", "rgba", "_",
    ];
    let mut cols = columns(cloud, normals, &["rgb"], "label", &reserved)?;
    let (mut names, mut sizes, mut types, mut counts) = (vec![], vec![], vec![], vec![]);
    for c in &mut cols {
        // PCL's labels are unsigned; the bits of -1 read back as -1.
        if let (Values::I32(v), "label") = (c.values, c.name) {
            c.values = Values::U32(v);
        }
        let ty = match c.values {
            Values::I32(_) => "I",
            Values::U32(_) => "U",
            Values::F32(_) | Values::PackedRgb(_) | Values::Color(_) => "F",
        };
        names.push(c.name.to_owned());
        sizes.push("4".to_owned());
        types.push(ty.to_owned());
        counts.push(c.count.to_string());
    }
    let n = cloud.len();
    let data = match encoding {
        Encoding::Binary => "binary",
        Encoding::Ascii => "ascii",
    };
    let header = format!(
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS {}\nSIZE {}\n\
         TYPE {}\nCOUNT {}\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA {data}\n",
        names.join(" "),
        sizes.join(" "),
        types.join(" "),
        counts.join(" ")
    );
    w.write_all(header.as_bytes())?;
    write_body(&mut w, &cols, n, encoding)?;
    w.flush()?;
    Ok(())
}

fn builtin(f: &Field) -> Option<Builtin> {
    Some(match f.name.as_str() {
        "x" => Builtin::Position(0),
        "y" => Builtin::Position(1),
        "z" => Builtin::Position(2),
        "normal_x" => Builtin::Normal(0),
        "normal_y" => Builtin::Normal(1),
        "normal_z" => Builtin::Normal(2),
        "rgb" | "rgba" if f.ty.size() == 4 => Builtin::PackedRgb,
        "label" if !f.ty.is_float() && f.ty.size() <= 4 => Builtin::Label,
        _ => return None,
    })
}

const KEYS: [&str; 10] = [
    "VERSION",
    "FIELDS",
    "SIZE",
    "TYPE",
    "COUNT",
    "WIDTH",
    "HEIGHT",
    "VIEWPOINT",
    "POINTS",
    "DATA",
];

fn scalar(ty: &str, size: usize) -> Result<Scalar> {
    Ok(match (ty, size) {
        ("I", 1) => Scalar::I8,
        ("I", 2) => Scalar::I16,
        ("I", 4) => Scalar::I32,
        ("I", 8) => Scalar::I64,
        ("U", 1) => Scalar::U8,
        ("U", 2) => Scalar::U16,
        ("U", 4) => Scalar::U32,
        ("U", 8) => Scalar::U64,
        ("F", 4) => Scalar::F32,
        ("F", 8) => Scalar::F64,
        _ => {
            return Err(format_error(format!(
                "unknown PCD type {ty} of size {size}"
            )));
        }
    })
}

#[derive(Debug)]
struct Header {
    fields: Vec<Field>,
    points: usize,
    data: String,
}

impl Header {
    fn parse(lines: &[String]) -> Result<Self> {
        let mut keys: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for line in lines
            .iter()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let mut words = line.split_ascii_whitespace();
            let key = words.next().unwrap_or_default();
            if !KEYS.contains(&key) {
                return Err(format_error(format!("unexpected PCD header line {line:?}")));
            }
            if keys.insert(key, words.collect()).is_some() {
                return Err(format_error(format!("{key} appears twice in the header")));
            }
        }
        let get = |key| keys.get(key).map_or(&[][..], Vec::as_slice);
        let numbers = |key| -> Result<Vec<usize>> {
            get(key)
                .iter()
                .map(|v| {
                    v.parse()
                        .map_err(|_| format_error(format!("invalid {key} {v:?}")))
                })
                .collect()
        };
        let one = |key| -> Result<Option<usize>> {
            match numbers(key)?.as_slice() {
                [] if !keys.contains_key(key) => Ok(None),
                [v] => Ok(Some(*v)),
                _ => Err(format_error(format!("{key} needs one value"))),
            }
        };
        let names = get("FIELDS");
        let sizes = numbers("SIZE")?;
        let types = get("TYPE");
        let counts = if keys.contains_key("COUNT") {
            numbers("COUNT")?
        } else {
            vec![1; names.len()]
        };
        if names.is_empty() || [sizes.len(), types.len(), counts.len()] != [names.len(); 3] {
            return Err(format_error(
                "FIELDS, SIZE, TYPE and COUNT need one entry per field",
            ));
        }
        if counts
            .iter()
            .try_fold(0, |a: usize, &c| a.checked_add(c))
            .is_none_or(|t| t > MAX_VALUES_PER_POINT)
            || counts.contains(&0)
        {
            return Err(format_error(
                "COUNT must be between 1 and 65536 values per point",
            ));
        }
        let mut fields = Vec::with_capacity(names.len());
        for (((name, size), ty), count) in names.iter().zip(&sizes).zip(types).zip(&counts) {
            let ty = scalar(ty, *size)?;
            fields.push(Field {
                name: (*name).to_owned(),
                ty,
                count: *count,
            });
        }
        let grid = match (one("WIDTH")?, one("HEIGHT")?) {
            (Some(w), h) => Some(
                w.checked_mul(h.unwrap_or(1))
                    .ok_or_else(|| format_error("WIDTH * HEIGHT overflows"))?,
            ),
            (None, None) => None,
            (None, Some(_)) => return Err(format_error("HEIGHT without WIDTH")),
        };
        let points = match (one("POINTS")?, grid) {
            (Some(p), Some(g)) if p != g => {
                return Err(format_error(format!(
                    "POINTS {p} is not WIDTH * HEIGHT = {g}"
                )));
            }
            (Some(p), _) | (None, Some(p)) => p,
            (None, None) => return Err(format_error("the header has no POINTS or WIDTH")),
        };
        let data = match get("DATA") {
            [d] => (*d).to_owned(),
            _ => return Err(format_error("DATA needs one value")),
        };
        Ok(Self {
            fields,
            points,
            data,
        })
    }
}

/// The row-major records of a `binary_compressed` body, whose LZF data holds each field's
/// values for all points in turn.
fn decompress(body: &[u8], fields: &[Field], n: usize, stride: usize) -> Result<Vec<u8>> {
    let mut sizes = Bytes {
        data: body,
        pos: 0,
        big: false,
    };
    let to_usize = |v: u64| usize::try_from(v).map_err(|_| format_error("size overflows"));
    let packed = to_usize(sizes.value(Scalar::U32)?)?;
    let raw = to_usize(sizes.value(Scalar::U32)?)?;
    if n.checked_mul(stride) != Some(raw) {
        return Err(format_error(format!(
            "the uncompressed size {raw} is not {n} points of {stride} bytes"
        )));
    }
    // Bytes after the compressed block are ignored, as in `read`.
    if body.len() - 8 < packed || raw > packed.saturating_mul(MAX_LZF_RATIO) {
        return Err(format_error("the compressed size does not match the data"));
    }
    let columns = lzf_decompress(&body[8..8 + packed], raw)?;
    let mut rows = vec![0; raw];
    let (mut start, mut offset) = (0, 0);
    for f in fields {
        let width = f.ty.size() * f.count;
        for (i, value) in columns[start..start + n * width]
            .chunks_exact(width)
            .enumerate()
        {
            rows[i * stride + offset..][..width].copy_from_slice(value);
        }
        start += n * width;
        offset += width;
    }
    Ok(rows)
}

/// Decompresses LZF data that must yield exactly `expected` bytes.
fn lzf_decompress(input: &[u8], expected: usize) -> Result<Vec<u8>> {
    let corrupt = || format_error("corrupt binary_compressed data");
    let mut out = Vec::with_capacity(expected);
    let mut i = 0;
    while let Some(&ctrl) = input.get(i) {
        let ctrl = usize::from(ctrl);
        i += 1;
        if ctrl < 32 {
            let literal = input.get(i..i + ctrl + 1).ok_or_else(corrupt)?;
            out.extend_from_slice(literal);
            i += ctrl + 1;
        } else {
            let mut len = ctrl >> 5;
            if len == 7 {
                len += usize::from(*input.get(i).ok_or_else(corrupt)?);
                i += 1;
            }
            len += 2;
            let back = ((ctrl & 0x1f) << 8) + usize::from(*input.get(i).ok_or_else(corrupt)?) + 1;
            i += 1;
            let from = out.len().checked_sub(back).ok_or_else(corrupt)?;
            if back >= len {
                out.extend_from_within(from..from + len);
            } else {
                // Overlapping references repeat the bytes just written.
                for k in from..from + len {
                    out.push(out[k]);
                }
            }
        }
        if out.len() > expected {
            return Err(corrupt());
        }
    }
    if out.len() != expected {
        return Err(corrupt());
    }
    Ok(out)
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

    /// LZF with literal runs only, which every LZF decoder accepts.
    fn lzf_literals(data: &[u8]) -> Vec<u8> {
        data.chunks(32)
            .flat_map(|c| {
                std::iter::once(u8::try_from(c.len() - 1).unwrap()).chain(c.iter().copied())
            })
            .collect()
    }

    /// `binary` re-encoded as `binary_compressed`.
    fn compress(binary: &[u8], fields: &[(usize, usize)]) -> Vec<u8> {
        let at = binary
            .windows(12)
            .position(|w| w == b"DATA binary\n")
            .unwrap();
        let rows = &binary[at + 12..];
        let stride: usize = fields.iter().map(|(s, c)| s * c).sum();
        let n = rows.len() / stride;
        let mut columns = Vec::new();
        let mut offset = 0;
        for (size, count) in fields {
            for row in rows.chunks(stride) {
                columns.extend_from_slice(&row[offset..offset + size * count]);
            }
            offset += size * count;
        }
        assert_eq!(columns.len(), n * stride);
        let packed = lzf_literals(&columns);
        let mut out = binary[..at].to_vec();
        out.extend_from_slice(b"DATA binary_compressed\n");
        out.extend_from_slice(&u32::try_from(packed.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(columns.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&packed);
        out
    }

    /// The fields of [`sample`] as (size, count).
    const SAMPLE_FIELDS: [(usize, usize); 10] = [(4, 1); 10];

    #[test]
    fn round_trips_every_encoding() {
        let pc = sample(300);
        for encoding in [Encoding::Binary, Encoding::Ascii] {
            assert_eq!(
                read(&write_vec(&pc, encoding)[..]).unwrap(),
                pc,
                "{encoding:?}"
            );
        }
        let compressed = compress(&write_vec(&pc, Encoding::Binary), &SAMPLE_FIELDS);
        assert_eq!(read(&compressed[..]).unwrap(), pc);
        let empty = PointCloud::new(vec![]).unwrap();
        assert_eq!(
            read(&write_vec(&empty, Encoding::Binary)[..]).unwrap(),
            empty
        );
    }

    #[test]
    fn writes_pcl_header() {
        let text = String::from_utf8(write_vec(&sample(2), Encoding::Ascii)).unwrap();
        assert!(
            text.contains(
                "FIELDS x y z normal_x normal_y normal_z rgb label ids intensity\n\
             SIZE 4 4 4 4 4 4 4 4 4 4\nTYPE F F F F F F F U I F\nCOUNT 1 1 1 1 1 1 1 1 1 1\n\
             WIDTH 2\nHEIGHT 1\n"
            ),
            "{text}"
        );
        // Label -1 as PCL's unsigned type.
        assert!(text.contains(" 4294967295 "), "{text}");
    }

    #[test]
    fn wide_attributes_and_covariances_round_trip() {
        let mut pc = PointCloud::new(vec![0.0; 6]).unwrap();
        let cov = Attribute::F32(
            Buffer::new((0..18_u8).map(f32::from).collect(), vec![2, 3, 3]).unwrap(),
        );
        let fpfh =
            Attribute::F32(Buffer::new((0..66_u8).map(f32::from).collect(), vec![2, 33]).unwrap());
        let grid = Attribute::I32(Buffer::new((0..8).collect(), vec![2, 2, 2]).unwrap());
        pc.set_attribute(PointCloud::COVARIANCES, cov).unwrap();
        pc.set_attribute("fpfh", fpfh).unwrap();
        pc.set_attribute("grid", grid).unwrap();
        for encoding in [Encoding::Binary, Encoding::Ascii] {
            let back = read(&write_vec(&pc, encoding)[..]).unwrap();
            assert_eq!(
                back.attribute(PointCloud::COVARIANCES),
                pc.attribute(PointCloud::COVARIANCES)
            );
            assert_eq!(back.attribute("fpfh"), pc.attribute("fpfh"));
            assert_eq!(back.attribute("grid").unwrap().shape(), &[2, 4]);
        }
    }

    /// An organized 2x2 cloud as PCL writes it, with a NaN point, `rgba` as `U 4`, padding,
    /// double curvature and a label of type `U 2`.
    const PCL_ASCII: &str = "# .PCD v.7 - Point Cloud Data file format\nVERSION .7\n\
        FIELDS x y z rgba _ curvature label\nSIZE 4 4 4 4 1 8 2\nTYPE F F F U U F U\n\
        COUNT 1 1 1 1 3 1 1\nWIDTH 2\nHEIGHT 2\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 4\nDATA ascii\n\
        1 2 3 4278255360 0 0 0 0.5 7\nnan nan nan 0 0 0 0 0 0\n0 0 1 16711935 0 0 0 0.25 1\n\
        -1 -2 -3 16777215 0 0 0 1e-300 65535\n";

    #[test]
    fn reads_organized_pcl_clouds_and_keeps_nan() {
        let pc = read(PCL_ASCII.as_bytes()).unwrap();
        assert_eq!(pc.len(), 4);
        let pos = pc.positions().as_slice().unwrap();
        assert!(pos[3..6].iter().all(|v| v.is_nan()));
        assert_eq!(pos[9..], [-1.0, -2.0, -3.0]);
        assert_eq!(
            f32s(&pc, PointCloud::COLORS)[..6],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            f32s(&pc, PointCloud::COLORS)[6..],
            [1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        );
        assert_eq!(f32s(&pc, "curvature"), [0.5, 0.0, 0.25, 0.0]);
        assert_eq!(
            pc.attribute(PointCloud::LABELS),
            Some(&Attribute::I32(
                Buffer::new(vec![7, 0, 1, 65535], vec![4]).unwrap()
            ))
        );
    }

    #[test]
    fn reads_packed_float_rgb_in_binary() {
        let header =
            "VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\nWIDTH 1\nDATA binary\n";
        let mut file = header.as_bytes().to_vec();
        for v in [1.0_f32, 2.0, 3.0, f32::from_bits(0x00FF_8000)] {
            file.extend_from_slice(&v.to_le_bytes());
        }
        let pc = read(&file[..]).unwrap();
        assert_eq!(f32s(&pc, PointCloud::COLORS), [1.0, 128.0 / 255.0, 0.0]);
        let compressed = compress(&file, &[(4, 1); 4]);
        assert_eq!(read(&compressed[..]).unwrap(), pc);
    }

    #[test]
    fn lzf_follows_back_references() {
        // "abc", then 7 bytes from 3 back (overlapping), then 3 bytes from 10 back.
        let data = [2, b'a', b'b', b'c', 0b1010_0000, 2, 0b0010_0000, 9];
        assert_eq!(lzf_decompress(&data, 13).unwrap(), b"abcabcabcaabc");
        let long = [0, b'x', 0b1110_0000, 1, 0];
        assert_eq!(lzf_decompress(&long, 11).unwrap(), [b'x'; 11]);
        for bad in [&[5, 1][..], &[0b0010_0000, 0][..], &[0, 1, 0b1110_0000][..]] {
            assert!(lzf_decompress(bad, 3).is_err(), "{bad:?}");
        }
        assert!(lzf_decompress(&data, 12).is_err());
        assert!(lzf_decompress(&data, 14).is_err());
    }

    #[test]
    fn lzf_rejects_adversarial_input() {
        // Two literals, then a reference reaching back exactly to the start, then one byte
        // further, before the start of the output.
        assert_eq!(
            lzf_decompress(&[1, b'a', b'b', 0b0010_0000, 1], 5).unwrap(),
            b"ababa"
        );
        assert!(lzf_decompress(&[1, b'a', b'b', 0b0010_0000, 2], 5).is_err());
        // The longest reference overruns a smaller declared size.
        assert!(lzf_decompress(&[0, b'x', 0b1110_0000, 255, 0], 100).is_err());
        assert_eq!(lzf_decompress(&[], 0).unwrap(), b"");
        assert!(lzf_decompress(&[], 1).is_err());
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let input = state.to_le_bytes();
            let expected = usize::try_from(state >> 58).unwrap();
            if let Ok(out) = lzf_decompress(&input[..usize::try_from(state % 9).unwrap()], expected)
            {
                assert_eq!(out.len(), expected);
            }
        }
        // A compressed size that disagrees with the data.
        let header = "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 1\nDATA binary_compressed\n";
        let mut file = header.as_bytes().to_vec();
        file.extend_from_slice(&13_u32.to_le_bytes());
        file.extend_from_slice(&12_u32.to_le_bytes());
        file.extend_from_slice(&lzf_literals(&[0; 12]));
        assert!(read(&file[..]).is_ok());
        let at = file.len() - 21;
        file[at] = 14;
        assert!(matches!(read(&file[..]), Err(Error::Format(_))));
    }

    #[test]
    fn rejects_malformed_files() {
        let good = "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 1\n\
            HEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3\n";
        assert!(read(good.as_bytes()).is_ok());
        let bad = [
            ("sizes", good.replace("SIZE 4 4 4", "SIZE 4 4")),
            ("type", good.replace("TYPE F F F", "TYPE F F X")),
            ("half", good.replace("SIZE 4 4 4", "SIZE 4 4 2")),
            ("count 0", good.replace("COUNT 1 1 1", "COUNT 1 1 0")),
            ("count x", good.replace("COUNT 1 1 1", "COUNT 1 1 3")),
            (
                "huge count",
                good.replace("COUNT 1 1 1", "COUNT 1 1 18446744073709551615"),
            ),
            ("points", good.replace("POINTS 1", "POINTS 2")),
            (
                "no points",
                good.replace("WIDTH 1\nHEIGHT 1\nPOINTS 1\n", ""),
            ),
            ("width", good.replace("WIDTH 1", "WIDTH 1 2")),
            ("twice", good.replace("HEIGHT 1", "HEIGHT 1\nHEIGHT 1")),
            ("unknown key", good.replace("HEIGHT 1", "COLOR 1")),
            ("no z", good.replace("x y z", "x y w")),
            ("data", good.replace("DATA ascii", "DATA binary_lz4")),
            ("short", good.replace("1 2 3", "1 2")),
            ("long", good.replace("1 2 3", "1 2 3 4")),
            ("value", good.replace("1 2 3", "1 2 e")),
            (
                "int value",
                good.replace("TYPE F F F", "TYPE F F U")
                    .replace("1 2 3", "1 2 -3"),
            ),
            (
                "partial normals",
                good.replace("x y z", "x y z normal_x")
                    .replace("4 4 4", "4 4 4 4")
                    .replace("F F F", "F F F F")
                    .replace("1 1 1", "1 1 1 1")
                    .replace("1 2 3", "1 2 3 0"),
            ),
            ("no data", good.replace("DATA ascii\n1 2 3\n", "")),
        ];
        for (what, file) in bad {
            assert!(
                matches!(read(file.as_bytes()), Err(Error::Format(_))),
                "{what}"
            );
        }
        let binary = write_vec(&sample(3), Encoding::Binary);
        let mut file = binary.clone();
        file.resize(binary.len() - 1, 0);
        assert!(matches!(read(&file[..]), Err(Error::Format(_))), "short");
        let mut file = binary.clone();
        file.push(0);
        assert_eq!(read(&file[..]).unwrap(), read(&binary[..]).unwrap(), "long");
    }

    #[test]
    fn ignores_bytes_after_binary_data() {
        let binary = write_vec(&sample(20), Encoding::Binary);
        let compressed = compress(&binary, &SAMPLE_FIELDS);
        let garbage: Vec<u8> = (0..=255).cycle().take(4096).collect();
        for file in [binary, compressed] {
            let expected = read(&file[..]).unwrap();
            for tail in [&b"\n"[..], &garbage] {
                let long = [&file[..], tail].concat();
                assert_eq!(read(&long[..]).unwrap(), expected, "{}", tail.len());
            }
        }
    }

    #[test]
    fn ignores_data_after_ascii_points() {
        let file = String::from_utf8(write_vec(&sample(20), Encoding::Ascii)).unwrap();
        let expected = read(file.as_bytes()).unwrap();
        let last = file.lines().last().unwrap();
        for tail in [&format!("{last}\n")[..], "garbage \u{1} text", "\n\n  \n"] {
            let long = file.clone() + tail;
            assert_eq!(read(long.as_bytes()).unwrap(), expected, "{tail:?}");
        }
        let two = "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 2\nDATA ascii\n";
        // CRLF, blank lines and a last row without newline.
        let pc = read(format!("{two}1 2 3\r\n\r\n \t\n4 5 6").as_bytes()).unwrap();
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
    fn reads_integer_fields_written_as_floats() {
        let file = |label: &str| {
            format!(
                "VERSION 0.7\nFIELDS x y z label\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n\
                WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n1 2 3 {label}\n"
            )
        };
        let labels = |l: &str| match read(file(l).as_bytes())
            .unwrap()
            .attribute(PointCloud::LABELS)
        {
            Some(Attribute::I32(b)) => b.as_slice().unwrap().to_vec(),
            other => panic!("{other:?}"),
        };
        assert_eq!(labels("7.0"), [7]);
        assert_eq!(labels("-0"), [0]);
        for label in ["7.5", "-1.0", "4294967296.0"] {
            assert!(
                matches!(read(file(label).as_bytes()), Err(Error::Format(_))),
                "{label}"
            );
        }
    }

    #[test]
    fn absurd_counts_fail_before_allocating() {
        let header = |data: &str| {
            format!(
                "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 1000000\nHEIGHT 1000000\nDATA {data}\n"
            )
        };
        for data in ["ascii", "binary"] {
            let file = header(data) + "1 2 3\n";
            assert!(
                matches!(read(file.as_bytes()), Err(Error::Format(_))),
                "{data}"
            );
        }
        // A tiny compressed body that claims 12 TB uncompressed.
        let mut file = header("binary_compressed").into_bytes();
        file.extend_from_slice(&2_u32.to_le_bytes());
        file.extend_from_slice(&u32::MAX.to_le_bytes());
        file.extend_from_slice(&[0, 0]);
        assert!(matches!(read(&file[..]), Err(Error::Format(_))));
        let mut bomb = header("binary_compressed")
            .replace("1000000\nHEIGHT 1000000", "1000\nHEIGHT 1000")
            .into_bytes();
        bomb.extend_from_slice(&2_u32.to_le_bytes());
        bomb.extend_from_slice(&12_000_000_u32.to_le_bytes());
        bomb.extend_from_slice(&[0, 0]);
        assert!(matches!(read(&bomb[..]), Err(Error::Format(_))));
    }

    #[test]
    fn refuses_reserved_names() {
        let mut pc = PointCloud::new(vec![0.0; 3]).unwrap();
        pc.set_attribute(
            "rgb",
            Attribute::F32(Buffer::new(vec![0.0], vec![1]).unwrap()),
        )
        .unwrap();
        assert!(matches!(
            write(Vec::new(), &pc, Encoding::Binary),
            Err(Error::Format(_))
        ));
    }

    #[test]
    fn refuses_a_float_label_next_to_labels() {
        let mut pc = sample(2);
        let label = Attribute::F32(Buffer::new(vec![0.5; 2], vec![2]).unwrap());
        pc.set_attribute("label", label).unwrap();
        assert!(matches!(
            write(Vec::new(), &pc, Encoding::Binary),
            Err(Error::Format(_))
        ));
    }

    #[test]
    fn survives_random_corruption() {
        let pc = sample(20);
        let binary = write_vec(&pc, Encoding::Binary);
        fuzz(&binary, |d| read(d));
        fuzz(&write_vec(&pc, Encoding::Ascii), |d| read(d));
        fuzz(&compress(&binary, &SAMPLE_FIELDS), |d| read(d));
        fuzz(PCL_ASCII.as_bytes(), |d| read(d));
    }
}
