//! STL: binary and ascii triangle soups.
//!
//! STL stores three vertices per triangle and a normal per triangle, nothing else.
//! Reading keeps the vertices as stored, three per triangle, as `Open3D` does;
//! [`TriangleMesh::remove_duplicated_vertices`] joins them. The stored normals become the
//! face attribute [`PointCloud::NORMALS`]. The 2-byte attribute of binary triangles, which
//! some programs use for colors in incompatible ways, is skipped.

use std::io::{Read, Write};

use super::{Encoding, format_error, rows, tokens};
use crate::core::{Attribute, Buffer, Error, PointCloud, Result};
use crate::mesh::TriangleMesh;

/// Reads a binary or ascii STL file.
///
/// A file is ascii when it starts with `solid` and its size does not match the triangle
/// count of a binary file; some binary writers also start the header with `solid`.
///
/// # Errors
/// [`Error::Format`] when a binary file is shorter than its triangle count says, or an
/// ascii file breaks the `solid`, `facet normal`, `outer loop`, `vertex`, `endloop`,
/// `endfacet`, `endsolid` structure, has a loop with other than 3 vertices or an invalid
/// number; [`Error::Io`] when reading fails. Data after the last binary triangle is ignored.
pub fn read(mut r: impl Read) -> Result<TriangleMesh> {
    // Grows with the bytes actually read, never with a count claimed in the file.
    let mut data = Vec::new();
    r.read_to_end(&mut data)?;
    let count = data
        .get(80..84)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize);
    let exact = count
        .is_some_and(|n| n.checked_mul(50).and_then(|b| b.checked_add(84)) == Some(data.len()));
    let (positions, normals) = if data.starts_with(b"solid") && !exact {
        read_ascii(&data)?
    } else {
        read_binary(&data, count)?
    };
    let faces = normals.len() / 3;
    let vertices = PointCloud::new(positions)?;
    let corners = u32::try_from(3 * faces)
        .map_err(|_| format_error(format!("{faces} triangles exceed the u32 indices")))?;
    let mut mesh = TriangleMesh::new(vertices, (0..corners).collect())?;
    mesh.set_face_attribute(
        PointCloud::NORMALS,
        Attribute::F32(Buffer::new(normals, vec![faces, 3])?),
    )?;
    Ok(mesh)
}

fn read_binary(data: &[u8], count: Option<usize>) -> Result<(Vec<f32>, Vec<f32>)> {
    let n = count.ok_or_else(|| format_error("the STL file is shorter than its header"))?;
    if n.checked_mul(50).is_none_or(|need| need > data.len() - 84) {
        return Err(format_error(format!(
            "the STL header claims {n} triangles, more than the {} bytes of data hold",
            data.len() - 84
        )));
    }
    let (mut positions, mut normals) = (Vec::with_capacity(9 * n), Vec::with_capacity(3 * n));
    for rec in data[84..84 + 50 * n].as_chunks::<50>().0 {
        let f = |k: usize| {
            f32::from_le_bytes([rec[4 * k], rec[4 * k + 1], rec[4 * k + 2], rec[4 * k + 3]])
        };
        normals.extend((0..3).map(f));
        positions.extend((3..12).map(f));
    }
    Ok((positions, normals))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Outside,
    Solid,
    Facet,
    Loop(usize),
    Looped,
}

fn read_ascii(data: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
    let (mut positions, mut normals) = (Vec::new(), Vec::new());
    let mut state = State::Outside;
    for (line, row) in rows(data).enumerate() {
        let mut t = tokens(row);
        let word = t.next().unwrap_or_default();
        state = match (state, word) {
            (State::Outside, b"solid") | (State::Looped, b"endfacet") => State::Solid,
            (State::Solid, b"endsolid") => State::Outside,
            (State::Solid, b"facet") if t.next() == Some(b"normal") => {
                three(&mut t, line, &mut normals)?;
                State::Facet
            }
            (State::Facet, b"outer") if t.next() == Some(b"loop") => State::Loop(0),
            (State::Loop(k), b"vertex") if k < 3 => {
                three(&mut t, line, &mut positions)?;
                State::Loop(k + 1)
            }
            (State::Loop(3), b"endloop") => State::Looped,
            _ => {
                return Err(format_error(format!(
                    "unexpected ascii STL line {}: {:?}",
                    line + 1,
                    String::from_utf8_lossy(row.trim_ascii())
                )));
            }
        };
        // Only names may follow solid and endsolid.
        if !matches!(word, b"solid" | b"endsolid") && t.next().is_some() {
            return Err(format_error(format!(
                "line {} holds extra values",
                line + 1
            )));
        }
    }
    if state != State::Outside {
        return Err(format_error("the ascii STL file ends inside a solid"));
    }
    Ok((positions, normals))
}

fn three<'a>(
    t: &mut impl Iterator<Item = &'a [u8]>,
    line: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    for _ in 0..3 {
        let tok = t.next().unwrap_or_default();
        let v = std::str::from_utf8(tok).ok().and_then(|s| s.parse().ok());
        out.push(v.ok_or_else(|| {
            format_error(format!(
                "{:?} on line {} is not a number",
                String::from_utf8_lossy(tok),
                line + 1
            ))
        })?);
    }
    Ok(())
}

/// Writes `mesh` as binary or ascii STL, with the face attribute [`PointCloud::NORMALS`] as
/// the triangle normals, or the computed unit normals when it is not set. Vertex attributes
/// and other face attributes are not written: STL has no place for them.
///
/// # Errors
/// [`Error::Format`] for a batch of more than one mesh; [`Error::Io`] when writing fails.
pub fn write(mut w: impl Write, mesh: &TriangleMesh, encoding: Encoding) -> Result<()> {
    if mesh.batch_size() != 1 {
        return Err(Error::Format(
            "a file holds one mesh; write each mesh of the batch separately".into(),
        ));
    }
    let positions = mesh.vertices().positions().as_slice()?;
    let tris = mesh.triangles().as_slice()?;
    let stored = match mesh.face_attribute(PointCloud::NORMALS) {
        Some(Attribute::F32(b)) => Some(b.as_slice()?),
        _ => None,
    };
    let normal = |f: usize| match stored {
        Some(s) => [s[3 * f], s[3 * f + 1], s[3 * f + 2]],
        None => mesh.face_normal(f),
    };
    let corner = |f: usize, k: usize| {
        let i = 3 * tris[3 * f + k] as usize;
        [positions[i], positions[i + 1], positions[i + 2]]
    };
    let mut out = Vec::new();
    match encoding {
        Encoding::Binary => {
            // Never "solid", which would make readers take the file for ascii.
            let mut header = [b' '; 80];
            header[..26].copy_from_slice(b"binary STL written by raum");
            out.extend_from_slice(&header);
            let faces = u32::try_from(mesh.num_faces())
                .map_err(|_| format_error("more than u32::MAX triangles"))?;
            out.extend_from_slice(&faces.to_le_bytes());
        }
        Encoding::Ascii => out.extend_from_slice(b"solid raum\n"),
    }
    for f in 0..mesh.num_faces() {
        let nrm = normal(f);
        match encoding {
            Encoding::Binary => {
                for v in [nrm, corner(f, 0), corner(f, 1), corner(f, 2)].as_flattened() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out.extend_from_slice(&[0, 0]);
            }
            Encoding::Ascii => {
                writeln!(out, "facet normal {} {} {}", nrm[0], nrm[1], nrm[2])?;
                out.extend_from_slice(b"outer loop\n");
                for k in 0..3 {
                    let [x, y, z] = corner(f, k);
                    writeln!(out, "vertex {x} {y} {z}")?;
                }
                out.extend_from_slice(b"endloop\nendfacet\n");
            }
        }
        if out.len() >= 1 << 16 {
            w.write_all(&out)?;
            out.clear();
        }
    }
    if encoding == Encoding::Ascii {
        out.extend_from_slice(b"endsolid raum\n");
    }
    w.write_all(&out)?;
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::tests::fuzz;
    use crate::mesh::tests::{CUBE, cube};

    fn stl(m: &TriangleMesh, encoding: Encoding) -> Vec<u8> {
        let mut out = Vec::new();
        write(&mut out, m, encoding).unwrap();
        out
    }

    fn normals(m: &TriangleMesh) -> &[f32] {
        match m.face_attribute(PointCloud::NORMALS) {
            Some(Attribute::F32(b)) => b.as_slice().unwrap(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn round_trips_as_a_triangle_soup() {
        let m = cube(2.0);
        let mut with_normals = m.clone();
        with_normals.compute_face_normals();
        let p = m.vertices().positions().as_slice().unwrap();
        let soup: Vec<f32> = CUBE
            .iter()
            .flat_map(|&i| p[3 * i as usize..3 * i as usize + 3].to_vec())
            .collect();
        for encoding in [Encoding::Binary, Encoding::Ascii] {
            let back = read(&stl(&m, encoding)[..]).unwrap();
            assert_eq!(
                back.vertices().positions().as_slice().unwrap(),
                soup.as_slice()
            );
            assert_eq!(
                back.triangles().as_slice().unwrap(),
                (0..36).collect::<Vec<_>>()
            );
            assert_eq!(normals(&back), normals(&with_normals));
            let joined = back.remove_duplicated_vertices();
            assert_eq!(joined.vertices().len(), 8);
            assert_eq!(joined.volume().unwrap(), [8.0]);
        }
        let bin = stl(&m, Encoding::Binary);
        assert_eq!(bin.len(), 84 + 12 * 50);
        assert!(bin.starts_with(b"binary STL written by raum   "));
        // Stored normals are written as they are, even when they do not match the triangle.
        let mut odd = m.clone();
        let n = Attribute::F32(Buffer::new(vec![0.5; 36], vec![12, 3]).unwrap());
        odd.set_face_attribute(PointCloud::NORMALS, n).unwrap();
        assert_eq!(
            normals(&read(&stl(&odd, Encoding::Ascii)[..]).unwrap()),
            [0.5; 36]
        );
        let empty = TriangleMesh::new(PointCloud::new(vec![]).unwrap(), vec![]).unwrap();
        for encoding in [Encoding::Binary, Encoding::Ascii] {
            let back = read(&stl(&empty, encoding)[..]).unwrap();
            assert_eq!((back.num_faces(), back.vertices().len()), (0, 0));
        }
    }

    #[test]
    fn reads_files_from_other_tools() {
        // Binary files whose header starts with "solid", as some CAD programs write them.
        let mut bin = stl(&cube(1.0), Encoding::Binary);
        bin[..5].copy_from_slice(b"solid");
        assert_eq!(read(&bin[..]).unwrap().num_faces(), 12);
        // Trailing bytes after a binary file are ignored.
        let mut padded = stl(&cube(1.0), Encoding::Binary);
        padded.extend_from_slice(&[0; 7]);
        assert_eq!(read(&padded[..]).unwrap().num_faces(), 12);
        let text = "solid my part 1\r\n  facet normal 0 0 1\r\n    outer loop\r\n      vertex 0 0 0\r\n\
            vertex 1e0 0 0\r\n vertex 0 1 -0\r\n endloop\r\n endfacet\r\nendsolid my part 1\r\n\
            \r\nsolid second\nfacet normal 0 0 0\nouter loop\nvertex 1 1 1\nvertex 2 1 1\n\
            vertex 1 2 1\nendloop\nendfacet\nendsolid\n";
        let m = read(text.as_bytes()).unwrap();
        assert_eq!(m.num_faces(), 2);
        assert_eq!(
            m.vertices().positions().as_slice().unwrap(),
            &[
                0., 0., 0., 1., 0., 0., 0., 1., 0., 1., 1., 1., 2., 1., 1., 1., 2., 1.
            ]
        );
        assert_eq!(normals(&m), [0., 0., 1., 0., 0., 0.]);
    }

    #[test]
    fn rejects_malformed_files() {
        let good = "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n\
            vertex 0 1 0\nendloop\nendfacet\nendsolid t\n";
        assert!(read(good.as_bytes()).is_ok());
        let bad = [
            (
                "four vertices",
                good.replace("endloop", "vertex 1 1 0\nendloop"),
            ),
            ("two vertices", good.replace("vertex 0 1 0\n", "")),
            ("no endsolid", good.replace("endsolid t\n", "")),
            ("number", good.replace("vertex 1 0 0", "vertex 1 x 0")),
            ("few values", good.replace("vertex 1 0 0", "vertex 1 0")),
            (
                "extra value",
                good.replace("vertex 1 0 0", "vertex 1 0 0 0"),
            ),
            ("no normal", good.replace("facet normal", "facet")),
            ("no loop", good.replace("outer loop\n", "")),
            (
                "nested",
                good.replace("facet normal", "solid\nfacet normal"),
            ),
        ];
        for (what, file) in &bad {
            assert!(
                matches!(read(file.as_bytes()), Err(Error::Format(_))),
                "{what}"
            );
        }
        let bin = stl(&cube(1.0), Encoding::Binary);
        assert!(matches!(read(&bin[..bin.len() - 1]), Err(Error::Format(_))));
        assert!(matches!(read(&bin[..40]), Err(Error::Format(_))));
        let mut huge = bin.clone();
        huge[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(read(&huge[..]), Err(Error::Format(_))));
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        let batch = TriangleMesh::batched(batch, vec![], vec![0, 0, 0]).unwrap();
        assert!(write(Vec::new(), &batch, Encoding::Binary).is_err());
    }

    #[test]
    fn survives_random_corruption() {
        let m = cube(1.0);
        fuzz(&stl(&m, Encoding::Binary), |d| read(d));
        fuzz(&stl(&m, Encoding::Ascii), |d| read(d));
    }
}
