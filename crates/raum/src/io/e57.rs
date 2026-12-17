//! E57 (ASTM E2807), reading only; see [`crate::io`] for the attribute mapping and the origin.

use std::io::{Read, Seek};

use ::e57::{CartesianCoordinate, E57Reader};

use super::{MAX_ROUNDING_M, check_finite_origin, format_error, relative};
use crate::core::{Attribute, Buffer, Error, PointCloud, Result};

/// Intensity as stored, f32 `[N]`; NaN where a point has none.
pub const INTENSITY: &str = "intensity";
/// Row of a point in the scan grid, i32 `[N]`.
pub const ROW: &str = "row";
/// Column of a point in the scan grid, i32 `[N]`.
pub const COLUMN: &str = "column";

/// Reads every scan of an E57 file as one cloud of a batch, in file order, with its pose
/// applied; positions are the coordinates minus `origin`, in meters.
///
/// Spherical coordinates are converted to Cartesian ones; points with neither, or only a
/// direction, are left out, and [`ROW`] and [`COLUMN`] keep the grid position of the others.
/// An attribute present in only some scans is NaN in the others, or -1 for rows and columns.
///
/// # Errors
/// [`Error::Value`] when `origin` is not finite or a coordinate moves by more than 0.1 mm when
/// rounded to f32 (pass an origin near the data), or a row or column does not fit i32;
/// [`Error::Format`] when the file is malformed, a scan pose quaternion has a norm more than
/// 1e-3 from 1 (others are normalized), or the file uses a feature the reader does not
/// support.
pub fn read<R: Read + Seek>(r: R, origin: [f64; 3]) -> Result<PointCloud> {
    check_finite_origin(origin)?;
    let mut reader = E57Reader::new(r).map_err(|e| e57_error(&e))?;
    let scans = reader.pointclouds();
    let has_color = scans.iter().any(::e57::PointCloud::has_color);
    let has_intensity = scans.iter().any(::e57::PointCloud::has_intensity);
    let has_grid = scans.iter().any(::e57::PointCloud::has_row_column);
    let (mut positions, mut offsets) = (Vec::new(), vec![0]);
    let (mut colors, mut intensity, mut rows, mut columns) = (vec![], vec![], vec![], vec![]);
    let index = |v: i64| {
        i32::try_from(v).map_err(|_| Error::Value(format!("row or column {v} does not fit i32")))
    };
    for scan in &scans {
        let mut scan = scan.clone();
        if let Some(t) = &mut scan.transform {
            t.rotation = unit(&t.rotation)?;
        }
        let mut points = reader.pointcloud_simple(&scan).map_err(|e| e57_error(&e))?;
        points.intensity_to_color(false);
        points.normalize_intensity(false);
        for p in points {
            let p = p.map_err(|e| e57_error(&e))?;
            let CartesianCoordinate::Valid { x, y, z } = p.cartesian else {
                continue;
            };
            positions.extend(relative([x, y, z], origin, [MAX_ROUNDING_M; 3])?);
            if has_color {
                colors.extend(p.color.map_or([f32::NAN; 3], |c| [c.red, c.green, c.blue]));
            }
            if has_intensity {
                intensity.push(p.intensity.unwrap_or(f32::NAN));
            }
            if has_grid {
                rows.push(index(p.row)?);
                columns.push(index(p.column)?);
            }
        }
        offsets.push(positions.len() / 3);
    }
    let n = positions.len() / 3;
    let mut pc = PointCloud::batched(positions, offsets)?;
    if has_color {
        let colors = Buffer::new(colors, vec![n, 3]).map(Attribute::F32)?;
        pc.set_attribute(PointCloud::COLORS, colors)?;
    }
    if has_intensity {
        pc.set_attribute(
            INTENSITY,
            Buffer::new(intensity, vec![n]).map(Attribute::F32)?,
        )?;
    }
    if has_grid {
        pc.set_attribute(ROW, Buffer::new(rows, vec![n]).map(Attribute::I32)?)?;
        pc.set_attribute(COLUMN, Buffer::new(columns, vec![n]).map(Attribute::I32)?)?;
    }
    Ok(pc)
}

/// How far from 1 the norm of a pose quaternion may be. Rounded or single-precision writers
/// stay below 1e-6; a larger error means the file does not hold a rotation.
const MAX_QUATERNION_NORM_ERROR: f64 = 1e-3;

/// `q` normalized, so that the pose is a rotation even when the file rounded its quaternion.
fn unit(q: &::e57::Quaternion) -> Result<::e57::Quaternion> {
    let norm = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    if norm.is_nan() || (norm - 1.0).abs() > MAX_QUATERNION_NORM_ERROR {
        return Err(format_error(format!(
            "E57: a scan pose quaternion has the norm {norm}, not 1"
        )));
    }
    Ok(::e57::Quaternion {
        w: q.w / norm,
        x: q.x / norm,
        y: q.y / norm,
        z: q.z / norm,
    })
}

fn e57_error(e: &::e57::Error) -> Error {
    format_error(format!("E57: {e}"))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ::e57::{
        E57Writer, Quaternion, Record, RecordDataType, RecordName, RecordValue, Transform,
        Translation,
    };

    use super::*;

    /// A scan of `points` `[x, y, z, intensity, red, row, column]`, with a pose when given.
    struct Scan {
        points: Vec<[f64; 7]>,
        pose: Option<Transform>,
        color: bool,
        spherical: bool,
    }

    fn record(name: RecordName, data_type: RecordDataType) -> Record {
        Record { name, data_type }
    }

    fn file(scans: &[Scan]) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        let mut w = E57Writer::new(&mut out, "file").unwrap();
        for (i, scan) in scans.iter().enumerate() {
            let mut proto = if scan.spherical {
                vec![
                    Record::SPHERICAL_RANGE_F64,
                    Record::SPHERICAL_AZIMUTH_F64,
                    Record::SPHERICAL_ELEVATION_F64,
                ]
            } else {
                vec![
                    Record::CARTESIAN_X_F64,
                    Record::CARTESIAN_Y_F64,
                    Record::CARTESIAN_Z_F64,
                    Record::CARTESIAN_INVALID_STATE,
                ]
            };
            proto.push(record(
                RecordName::Intensity,
                RecordDataType::Integer { min: 0, max: 4095 },
            ));
            if scan.color {
                proto.extend([
                    Record::COLOR_RED_U8,
                    Record::COLOR_GREEN_U8,
                    Record::COLOR_BLUE_U8,
                ]);
            }
            let index = RecordDataType::Integer { min: 0, max: 1023 };
            proto.push(record(RecordName::RowIndex, index.clone()));
            proto.push(record(RecordName::ColumnIndex, index));
            let mut pc = w.add_pointcloud(&format!("scan{i}"), proto).unwrap();
            pc.set_transform(scan.pose.clone());
            for p in &scan.points {
                #[expect(clippy::cast_possible_truncation, reason = "small test integers")]
                let int = |v: f64| RecordValue::Integer(v as i64);
                let mut values = if scan.spherical {
                    p[..3].iter().map(|&v| RecordValue::Double(v)).collect()
                } else {
                    let invalid = if p[0].is_nan() { 2.0 } else { 0.0 };
                    let v = |c: f64| RecordValue::Double(if c.is_nan() { 0.0 } else { c });
                    vec![v(p[0]), v(p[1]), v(p[2]), int(invalid)]
                };
                values.push(int(p[3]));
                if scan.color {
                    values.extend([int(p[4]), int(255.0 - p[4]), int(0.0)]);
                }
                values.extend([int(p[5]), int(p[6])]);
                pc.add_point(values).unwrap();
            }
            pc.finalize().unwrap();
        }
        w.finalize().unwrap();
        drop(w);
        out.into_inner()
    }

    fn pose(rotation_z_deg: f64, t: [f64; 3]) -> Transform {
        let half = rotation_z_deg.to_radians() / 2.0;
        Transform {
            rotation: Quaternion {
                w: half.cos(),
                x: 0.0,
                y: 0.0,
                z: half.sin(),
            },
            translation: Translation {
                x: t[0],
                y: t[1],
                z: t[2],
            },
        }
    }

    /// A Cartesian scan with colors and an invalid point, posed by `pose0`, and a spherical one
    /// turned by 90 degrees about z and moved by `translation`.
    fn two_scans(pose0: Option<Transform>, translation: [f64; 3]) -> Vec<u8> {
        file(&[
            Scan {
                points: vec![
                    [1.5, -2.0, 0.25, 100.0, 51.0, 0.0, 0.0],
                    [f64::NAN, 0.0, 0.0, 7.0, 0.0, 0.0, 1.0],
                    [0.0, 1e-3, 7.0, 4095.0, 255.0, 1.0, 0.0],
                ],
                pose: pose0,
                color: true,
                spherical: false,
            },
            Scan {
                points: vec![[2.0, 0.0, 0.0, 3.0, 0.0, 5.0, 6.0]],
                pose: Some(pose(90.0, translation)),
                color: false,
                spherical: true,
            },
        ])
    }

    fn read_bytes(bytes: &[u8], origin: [f64; 3]) -> Result<PointCloud> {
        read(Cursor::new(bytes), origin)
    }

    #[test]
    fn reads_scans_as_a_batch_with_poses_applied() {
        let pc = read_bytes(&two_scans(None, [1.0, 2.0, 3.0]), [0.0; 3]).unwrap();
        assert_eq!(pc.offsets(), [0, 2, 3]);
        let pos = pc.positions().as_slice().unwrap();
        assert_eq!(pos[..6], [1.5, -2.0, 0.25, 0.0, 1e-3, 7.0]);
        for (a, b) in pos[6..].iter().zip([1.0, 4.0, 3.0]) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        let f32s = |name| match pc.attribute(name) {
            Some(Attribute::F32(b)) => b.as_slice().unwrap().to_vec(),
            _ => panic!("{name}"),
        };
        let i32s = |name| match pc.attribute(name) {
            Some(Attribute::I32(b)) => b.as_slice().unwrap().to_vec(),
            _ => panic!("{name}"),
        };
        assert_eq!(f32s(INTENSITY), [100.0, 4095.0, 3.0]);
        let colors = f32s(PointCloud::COLORS);
        assert_eq!(colors[..6], [0.2, 0.8, 0.0, 1.0, 0.0, 0.0]);
        assert!(colors[6..].iter().all(|c| c.is_nan()));
        assert_eq!(i32s(ROW), [0, 1, 5]);
        assert_eq!(i32s(COLUMN), [0, 0, 6]);
        assert_eq!(pc.attributes().count(), 4);
    }

    #[test]
    fn origin_keeps_large_coordinates_exact() {
        let far = [512_345.123, 5_402_311.456, 431.0];
        let bytes = two_scans(Some(pose(0.0, far)), far);
        let err = read_bytes(&bytes, [0.0; 3]).unwrap_err();
        assert!(
            matches!(&err, Error::Value(m) if m.contains("origin near the data")),
            "{err}"
        );
        let origin = [512_000.0, 5_402_000.0, 400.0];
        let pc = read_bytes(&bytes, origin).unwrap();
        let expect = [
            346.623, 309.456, 31.25, 345.123, 311.457, 38.0, 345.123, 313.456, 31.0,
        ];
        for (a, b) in pc.positions().as_slice().unwrap().iter().zip(expect) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
        assert!(matches!(
            read_bytes(&bytes, [f64::INFINITY, 0.0, 0.0]),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn empty_files_and_scans_read() {
        let none = read_bytes(&file(&[]), [0.0; 3]).unwrap();
        assert_eq!((none.len(), none.batch_size()), (0, 0));
        let empty = Scan {
            points: vec![],
            pose: None,
            color: true,
            spherical: false,
        };
        let pc = read_bytes(&file(&[empty]), [0.0; 3]).unwrap();
        assert_eq!(pc.offsets(), [0, 0]);
        assert_eq!(pc.attribute(PointCloud::COLORS).unwrap().shape(), [0, 3]);
    }

    #[test]
    fn malformed_files_return_errors() {
        let valid = two_scans(None, [1.0, 2.0, 3.0]);
        for len in [0, 10, 48, 1000, valid.len() / 2, valid.len() - 1] {
            let r = read_bytes(&valid[..len], [0.0; 3]);
            assert!(matches!(r, Err(Error::Format(_))), "{len}");
        }
        crate::io::tests::fuzz(&valid, |b| read_bytes(b, [0.0; 3]));
    }

    #[test]
    fn pose_quaternions_are_normalized_or_rejected() {
        let turn = |scale: f64| {
            let mut p = pose(90.0, [1.0, 2.0, 3.0]);
            for c in [&mut p.rotation.w, &mut p.rotation.z] {
                *c *= scale;
            }
            two_scans(Some(p), [0.0; 3])
        };
        let unit = read_bytes(&turn(1.0), [0.0; 3]).unwrap();
        // (1.5, -2, 0.25) turned by 90 degrees about z and moved by (1, 2, 3).
        let first = &unit.positions().as_slice().unwrap()[..3];
        for (a, b) in first.iter().zip([3.0, 3.5, 3.25]) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        for scale in [1.0 + 9e-4, 1.0 - 9e-4] {
            let back = read_bytes(&turn(scale), [0.0; 3]).unwrap();
            let got = back.positions().as_slice().unwrap();
            for (a, b) in got.iter().zip(unit.positions().as_slice().unwrap()) {
                assert!((a - b).abs() < 1e-6, "{scale}: {a} {b}");
            }
        }
        for scale in [1.0 + 1.1e-3, 0.5, 0.0, f64::NAN] {
            let r = read_bytes(&turn(scale), [0.0; 3]);
            assert!(
                matches!(&r, Err(Error::Format(m)) if m.contains("quaternion")),
                "{scale}"
            );
        }
    }
}
