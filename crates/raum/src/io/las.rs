//! LAS and LAZ (`LASzip`); see [`crate::io`] for the attribute mapping and the origin.

use std::io::{Read, Seek, Write};

use las::point::Format;
use las::{Builder, PointDataBuilder, Reader, Transform, Vector, Writer};

use super::{MAX_ROUNDING_M, check_finite_origin, format_error, relative};
use crate::core::{Attribute, Buffer, Error, PointCloud, Result};

/// The names of the attributes that map to LAS point fields.
pub const INTENSITY: &str = "intensity";
/// See [`INTENSITY`].
pub const CLASSIFICATION: &str = "classification";
/// See [`INTENSITY`].
pub const RETURN_NUMBER: &str = "return_number";
/// See [`INTENSITY`].
pub const NUMBER_OF_RETURNS: &str = "number_of_returns";
/// Whole seconds of the GPS time, i32; see [`crate::io`].
pub const GPS_TIME_S: &str = "gps_time_s";
/// Nanoseconds of the GPS time within its second, i32 in `[0, 1e9)`; see [`crate::io`].
pub const GPS_TIME_NS: &str = "gps_time_ns";

/// Points are read in chunks of about this many bytes, so that memory grows with the data
/// actually there, not with the point count a header claims.
const CHUNK_BYTES: usize = 1 << 24;

/// Reads a LAS or LAZ file; positions are the file coordinates minus `origin`, in meters.
///
/// # Errors
/// [`Error::Value`] when `origin` is not finite or a coordinate moves by more than the larger
/// of half the file's resolution and 0.1 mm when rounded to f32 (pass an origin near the data),
/// or a GPS time is outside the i32 seconds range; [`Error::Format`] when the file is
/// malformed or ends early; [`Error::Io`] when reading fails.
pub fn read<R: Read + Seek + Send + Sync + 'static>(r: R, origin: [f64; 3]) -> Result<PointCloud> {
    check_finite_origin(origin)?;
    let mut r = r;
    check_evlr_length(&mut r)?;
    let mut reader = Reader::new(r).map_err(las_error)?;
    let t = *reader.header().transforms();
    let tolerance_m = [t.x, t.y, t.z].map(|t| (t.scale.abs() / 2.0).max(MAX_ROUNDING_M));
    let record_len = usize::from(reader.header().point_format().len()).max(1);
    let chunk = u64::try_from(CHUNK_BYTES / record_len).unwrap_or(1).max(1);
    let mut positions = Vec::new();
    let (mut intensity, mut class, mut ret, mut nret) = (vec![], vec![], vec![], vec![]);
    let (mut colors, mut seconds, mut nanos) = (vec![], vec![], vec![]);
    let format = *reader.header().point_format();
    loop {
        let pd = reader.read_points(chunk).map_err(las_error)?;
        if pd.is_empty() {
            break;
        }
        for ((x, y), z) in pd.x().zip(pd.y()).zip(pd.z()) {
            positions.extend(relative([x, y, z], origin, tolerance_m)?);
        }
        intensity.extend(pd.intensity().map(i32::from));
        class.extend(pd.classification().map(i32::from));
        ret.extend(pd.return_number().map(i32::from));
        nret.extend(pd.number_of_returns().map(i32::from));
        if let Some(rgb) = pd.rgb() {
            colors.extend(rgb.flat_map(|(r, g, b)| [r, g, b].map(|c| f32::from(c) / 65535.0)));
        }
        if let Some(times) = pd.gps_time() {
            for t in times {
                let (s, ns) = split_seconds(t).ok_or_else(|| {
                    Error::Value(format!("GPS time {t} s is outside the i32 seconds range"))
                })?;
                seconds.push(s);
                nanos.push(ns);
            }
        }
    }
    let n = positions.len() / 3;
    let mut pc = PointCloud::new(positions)?;
    let ints = |v: Vec<i32>| Buffer::new(v, vec![n]).map(Attribute::I32);
    pc.set_attribute(INTENSITY, ints(intensity)?)?;
    pc.set_attribute(CLASSIFICATION, ints(class)?)?;
    pc.set_attribute(RETURN_NUMBER, ints(ret)?)?;
    pc.set_attribute(NUMBER_OF_RETURNS, ints(nret)?)?;
    if format.has_color {
        let colors = Buffer::new(colors, vec![n, 3]).map(Attribute::F32)?;
        pc.set_attribute(PointCloud::COLORS, colors)?;
    }
    if format.has_gps_time {
        pc.set_attribute(GPS_TIME_S, ints(seconds)?)?;
        pc.set_attribute(GPS_TIME_NS, ints(nanos)?)?;
    }
    Ok(pc)
}

/// Writes `cloud` as LAS 1.4, or LAZ when `compress` is true, with positions plus `origin` as
/// the file coordinates; returns `w` once the file is complete.
///
/// The header offset is `origin`, and the scale of each axis is the power of two that fits
/// its largest coordinate into 31 bits, so every position at least 1/64 of the largest is
/// stored exactly; smaller ones round by at most 1/128 of the f32 spacing at the largest. Point format 0 to 3 is used, by whether the cloud has colors and
/// GPS times, or 6 and 7 when a classification is above 31 or a return number above 7;
/// format 6 and 7 always hold a GPS time, written as 0 when the cloud has none.
/// LAS stores GPS times as f64 seconds, which hold every nanosecond only below 2^23 s; larger
/// times round to the f64 spacing (60 ns near 4e8 s).
///
/// # Errors
/// [`Error::Format`] for a batch of more than one cloud; [`Error::Value`] for an attribute
/// LAS has no field for, a value that does not fit its field (see [`crate::io`]), a position
/// that is not finite, or an origin that is not finite; [`Error::Io`] when writing fails.
pub fn write<W: Write + Seek + Send + Sync + 'static>(
    w: W,
    cloud: &PointCloud,
    origin: [f64; 3],
    compress: bool,
) -> Result<W> {
    check_finite_origin(origin)?;
    let fields = Fields::of(cloud)?;
    let pos = cloud.positions().as_slice()?;
    let n = cloud.len();
    let transforms = transforms(pos, origin)?;
    let extended = fields
        .class
        .as_ref()
        .is_some_and(|c| c.iter().any(|&v| v > 31))
        || [&fields.ret, &fields.nret]
            .iter()
            .any(|f| f.as_ref().is_some_and(|r| r.iter().any(|&v| v > 7)));
    let has_gps = fields.gps.is_some();
    let has_color = fields.colors.is_some();
    let number = match (extended, has_gps, has_color) {
        (true, _, false) => 6,
        (true, _, true) => 7,
        (false, false, false) => 0,
        (false, true, false) => 1,
        (false, false, true) => 2,
        (false, true, true) => 3,
    };
    let mut format = Format::new(number).map_err(las_error)?;
    format.is_compressed = compress;
    let mut builder = Builder::from((1, 4));
    builder.point_format = format;
    builder.transforms = transforms;
    builder.generating_software = "raum".into();
    let header = builder.into_header().map_err(las_error)?;
    let mut writer = Writer::new(w, header).map_err(las_error)?;
    let record_len = usize::from(format.len());
    let chunk = (CHUNK_BYTES / record_len).max(1);
    for start in (0..n).step_by(chunk) {
        let mut bytes = Vec::with_capacity(chunk.min(n - start) * record_len);
        for i in start..n.min(start + chunk) {
            fields.record(i, pos, &transforms, extended, &mut bytes);
        }
        let points = PointDataBuilder::new()
            .with_format(format)
            .with_transforms(transforms)
            .build_from_bytes(bytes)
            .map_err(las_error)?;
        writer.write_points(&points).map_err(las_error)?;
    }
    writer.into_inner().map_err(las_error)
}

/// The values of the LAS fields of a cloud, checked to fit.
#[derive(Debug)]
struct Fields<'a> {
    intensity: Option<Vec<u16>>,
    class: Option<Vec<u8>>,
    ret: Option<Vec<u8>>,
    nret: Option<Vec<u8>>,
    gps: Option<(&'a [i32], &'a [i32])>,
    colors: Option<&'a [f32]>,
}

impl<'a> Fields<'a> {
    fn of(cloud: &'a PointCloud) -> Result<Self> {
        if cloud.batch_size() != 1 {
            return Err(format_error(
                "a file holds one cloud; write each cloud of the batch separately",
            ));
        }
        let unknown: Vec<_> = cloud
            .attributes()
            .map(|(name, _)| name)
            .filter(|name| {
                ![
                    INTENSITY,
                    CLASSIFICATION,
                    RETURN_NUMBER,
                    NUMBER_OF_RETURNS,
                    GPS_TIME_S,
                    GPS_TIME_NS,
                    PointCloud::COLORS,
                ]
                .contains(name)
            })
            .collect();
        if !unknown.is_empty() {
            return Err(Error::Value(format!(
                "LAS has no field for the attributes {unknown:?}; write a cloud without them"
            )));
        }
        let integers = |name, max| integers(cloud, name, max);
        let gps = match (cloud.attribute(GPS_TIME_S), cloud.attribute(GPS_TIME_NS)) {
            (None, None) => None,
            (Some(Attribute::I32(s)), Some(Attribute::I32(ns)))
                if s.shape().len() == 1 && ns.shape().len() == 1 =>
            {
                let ns = ns.as_slice()?;
                if ns.iter().any(|v| !(0..NS_PER_S).contains(v)) {
                    return Err(Error::Value(format!(
                        "{GPS_TIME_NS} must be in [0, {NS_PER_S})"
                    )));
                }
                Some((s.as_slice()?, ns))
            }
            _ => {
                return Err(Error::Value(format!(
                    "a GPS time needs both {GPS_TIME_S} and {GPS_TIME_NS} as i32 [N]"
                )));
            }
        };
        let colors = match cloud.attribute(PointCloud::COLORS) {
            Some(Attribute::F32(c)) => Some(c.as_slice()?),
            _ => None,
        };
        Ok(Self {
            intensity: narrow(integers(INTENSITY, u16::MAX.into())?),
            class: narrow(integers(CLASSIFICATION, 255)?),
            ret: narrow(integers(RETURN_NUMBER, 15)?),
            nret: narrow(integers(NUMBER_OF_RETURNS, 15)?),
            gps,
            colors,
        })
    }

    /// Appends the point record of point `i` in the layout of LAS 1.4 point formats 0 to 3
    /// (legacy) or 6 and 7 (extended).
    fn record(
        &self,
        i: usize,
        pos: &[f32],
        t: &Vector<Transform>,
        extended: bool,
        out: &mut Vec<u8>,
    ) {
        for (k, scale) in [t.x.scale, t.y.scale, t.z.scale].into_iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the scale fits every coordinate into 31 bits"
            )]
            let raw = (f64::from(pos[3 * i + k]) / scale).round() as i32;
            out.extend_from_slice(&raw.to_le_bytes());
        }
        let at = |v: &Option<Vec<u8>>| v.as_ref().map_or(0, |v| v[i]);
        let intensity = self.intensity.as_ref().map_or(0, |v| v[i]);
        out.extend_from_slice(&intensity.to_le_bytes());
        let (ret, nret, class) = (at(&self.ret), at(&self.nret), at(&self.class));
        let gps = self
            .gps
            .map_or(0.0, |(s, ns)| f64::from(s[i]) + f64::from(ns[i]) * 1e-9);
        if extended {
            // Returns, flags, classification, user data, scan angle (i16), point source id.
            out.extend_from_slice(&[ret | (nret << 4), 0, class, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&gps.to_le_bytes());
        } else {
            // Returns, classification, scan angle rank, user data, point source id.
            out.extend_from_slice(&[ret | (nret << 3), class, 0, 0, 0, 0]);
            if self.gps.is_some() {
                out.extend_from_slice(&gps.to_le_bytes());
            }
        }
        if let Some(c) = self.colors {
            for v in &c[3 * i..3 * i + 3] {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to [0, 65535] first; NaN becomes 0"
                )]
                let v = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
}

const NS_PER_S: i32 = 1_000_000_000;

/// `t` seconds as whole seconds and nanoseconds in `[0, 1e9)`; `None` if out of i32 range.
fn split_seconds(t: f64) -> Option<(i32, i32)> {
    let mut s = t.floor();
    let mut ns = ((t - s) * 1e9).round();
    if ns >= 1e9 {
        s += 1.0;
        ns = 0.0;
    }
    if !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&s) {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "s is checked to fit and ns is in [0, 1e9)"
    )]
    Some((s as i32, ns as i32))
}

/// The attribute `name` as integers in `[0, max]`; f32 values must be whole numbers.
fn integers(cloud: &PointCloud, name: &str, max: u32) -> Result<Option<Vec<u32>>> {
    let bad = || {
        Error::Value(format!(
            "LAS stores {name} as an integer in [0, {max}], one per point"
        ))
    };
    let Some(attr) = cloud.attribute(name) else {
        return Ok(None);
    };
    if attr.shape().len() != 1 {
        return Err(bad());
    }
    let values: Option<Vec<u32>> = match attr {
        Attribute::I32(b) => b
            .as_slice()?
            .iter()
            .map(|&v| u32::try_from(v).ok().filter(|&v| v <= max))
            .collect(),
        Attribute::F32(b) => b
            .as_slice()?
            .iter()
            .map(|&v| {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "checked to be a whole number in [0, max] first"
                )]
                let int = v as u32;
                (v.fract() == 0.0 && (0.0..=65535.0).contains(&v) && int <= max).then_some(int)
            })
            .collect(),
    };
    values.map(Some).ok_or_else(bad)
}

/// Values that [`integers`] checked to fit `T`.
fn narrow<T: TryFrom<u32>>(v: Option<Vec<u32>>) -> Option<Vec<T>> {
    v.map(|v| v.into_iter().filter_map(|x| T::try_from(x).ok()).collect())
}

/// Offset `origin` and, per axis, the power-of-two scale that fits the largest coordinate
/// into 31 bits.
fn transforms(pos: &[f32], origin: [f64; 3]) -> Result<Vector<Transform>> {
    if pos.iter().any(|p| !p.is_finite()) {
        return Err(Error::Value(
            "LAS cannot store positions that are NaN or infinite".into(),
        ));
    }
    let axis = |k: usize| {
        let max = pos
            .iter()
            .skip(k)
            .step_by(3)
            .fold(0.0_f64, |m, &p| m.max(f64::from(p).abs()));
        // 2^e >= max, so max / 2^(e - 30) <= 2^30 fits an i32 with room for rounding.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the exponent of a finite f32 is in [-150, 128]"
        )]
        let e = if max > 0.0 {
            max.log2().ceil() as i32
        } else {
            0
        };
        Transform {
            scale: 2.0_f64.powi(e - 30),
            offset: origin[k],
        }
    };
    Ok(Vector {
        x: axis(0),
        y: axis(1),
        z: axis(2),
    })
}

/// Fails when the first extended VLR of a LAS 1.4 file claims more bytes than the file has.
///
/// The `las` crate allocates that claimed length up front, and a failed allocation aborts the
/// process, so a corrupt or hostile length is caught here. Offsets are those of the LAS 1.4
/// header (R15, table 3); `r` is left where it started.
fn check_evlr_length(r: &mut (impl Read + Seek)) -> Result<()> {
    use std::io::SeekFrom;
    let start = r.stream_position()?;
    let end = r.seek(SeekFrom::End(0))?;
    let mut at = |pos: u64, buf: &mut [u8]| -> Result<bool> {
        r.seek(SeekFrom::Start(start.saturating_add(pos)))?;
        match r.read_exact(buf) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e.into()),
        }
    };
    let (mut version, mut first, mut count, mut len) = ([0; 2], [0; 8], [0; 4], [0; 8]);
    if at(24, &mut version)?
        && version[0] == 1
        && version[1] >= 4
        && at(235, &mut first)?
        && at(243, &mut count)?
    {
        let first = u64::from_le_bytes(first);
        // The EVLR header: reserved (2), user id (16), record id (2), record length (8), ...
        if first > 0
            && u32::from_le_bytes(count) > 0
            && at(first.saturating_add(20), &mut len)?
            && u64::from_le_bytes(len) > end.saturating_sub(start.saturating_add(first) + 60)
        {
            return Err(format_error("an extended VLR is longer than the file"));
        }
    }
    r.seek(SeekFrom::Start(start))?;
    Ok(())
}

fn las_error(e: las::Error) -> Error {
    match e {
        las::Error::Io(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            format_error("the data ends early")
        }
        las::Error::Io(e) => e.into(),
        e => format_error(format!("LAS: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn ints(v: Vec<i32>) -> Attribute {
        let n = v.len();
        Attribute::I32(Buffer::new(v, vec![n]).unwrap())
    }

    /// A cloud with every attribute LAS stores, positions on a grid the scale holds exactly
    /// and colors on the 16-bit grid.
    fn sample(n: usize) -> PointCloud {
        let pos = (0..3 * n)
            .map(|i| f32::from(u16::try_from(i).unwrap()) * 0.375 - 5.0)
            .collect();
        let mut pc = PointCloud::new(pos).unwrap();
        let idx = |f: fn(i32) -> i32| (0..n).map(|i| f(i32::try_from(i).unwrap())).collect();
        pc.set_attribute(INTENSITY, ints(idx(|i| (i * 1000).rem_euclid(65536))))
            .unwrap();
        pc.set_attribute(CLASSIFICATION, ints(idx(|i| i.rem_euclid(32))))
            .unwrap();
        pc.set_attribute(RETURN_NUMBER, ints(idx(|i| i.rem_euclid(8))))
            .unwrap();
        pc.set_attribute(NUMBER_OF_RETURNS, ints(idx(|i| 7 - i.rem_euclid(8))))
            .unwrap();
        pc.set_attribute(GPS_TIME_S, ints(idx(|i| 300_000 + i)))
            .unwrap();
        pc.set_attribute(
            GPS_TIME_NS,
            ints(idx(|i| (i * 123_457).rem_euclid(NS_PER_S))),
        )
        .unwrap();
        let colors = (0..3 * n)
            .map(|i| f32::from(u16::try_from(i * 2027 % 65536).unwrap()) / 65535.0)
            .collect();
        pc.set_attribute(
            PointCloud::COLORS,
            Attribute::F32(Buffer::new(colors, vec![n, 3]).unwrap()),
        )
        .unwrap();
        pc
    }

    /// Like `assert_eq!(a, b)`, naming the first attribute that differs.
    fn assert_same(a: &PointCloud, b: &PointCloud) {
        assert_eq!(a.positions(), b.positions());
        let names = |pc: &PointCloud| {
            pc.attributes()
                .map(|(n, _)| n.to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(a), names(b));
        for (name, attr) in a.attributes() {
            assert_eq!(Some(attr), b.attribute(name), "{name}");
        }
    }

    fn round_trip(pc: &PointCloud, origin: [f64; 3], compress: bool) -> PointCloud {
        let bytes = write(Cursor::new(Vec::new()), pc, origin, compress)
            .unwrap()
            .into_inner();
        read(Cursor::new(bytes), origin).unwrap()
    }

    fn without(pc: &PointCloud, names: &[&str]) -> PointCloud {
        let mut out = PointCloud::new(pc.positions().as_slice().unwrap().to_vec()).unwrap();
        for (name, attr) in pc.attributes() {
            if !names.contains(&name) {
                out.set_attribute(name, attr.clone()).unwrap();
            }
        }
        out
    }

    #[test]
    fn round_trips_every_format_exactly() {
        for compress in [false, true] {
            let pc = sample(300);
            assert_same(&round_trip(&pc, [0.0; 3], compress), &pc);
            // Formats 0 to 2 read back the fields they lack as zero or not at all.
            let plain = without(&pc, &[GPS_TIME_S, GPS_TIME_NS, PointCloud::COLORS]);
            assert_same(&round_trip(&plain, [0.0; 3], compress), &plain);
            let gps = without(&pc, &[PointCloud::COLORS]);
            assert_same(&round_trip(&gps, [0.0; 3], compress), &gps);
            let rgb = without(&pc, &[GPS_TIME_S, GPS_TIME_NS]);
            assert_same(&round_trip(&rgb, [0.0; 3], compress), &rgb);
        }
    }

    #[test]
    fn extended_formats_hold_large_classes_and_returns() {
        let mut pc = sample(40);
        let classes: Vec<i32> = (0..40).map(|i| i * 6).collect();
        pc.set_attribute(CLASSIFICATION, ints(classes)).unwrap();
        let returns: Vec<i32> = (0..40).map(|i: i32| i.rem_euclid(16)).collect();
        pc.set_attribute(RETURN_NUMBER, ints(returns)).unwrap();
        for compress in [false, true] {
            assert_same(&round_trip(&pc, [0.0; 3], compress), &pc);
            let no_gps = without(&pc, &[GPS_TIME_S, GPS_TIME_NS]);
            let back = round_trip(&no_gps, [0.0; 3], compress);
            assert_eq!(back.attribute(GPS_TIME_S), Some(&ints(vec![0; 40])));
            assert_same(&without(&back, &[GPS_TIME_S, GPS_TIME_NS]), &no_gps);
        }
    }

    #[test]
    fn origin_keeps_large_coordinates_exact() {
        let origin = [512_345.67, 5_402_311.25, 431.5];
        let pc = sample(50);
        assert_same(&round_trip(&pc, origin, true), &pc);
        let bytes = write(Cursor::new(Vec::new()), &pc, origin, false)
            .unwrap()
            .into_inner();
        let header = Reader::new(Cursor::new(bytes.clone())).unwrap();
        let t = header.header().transforms();
        assert_eq!([t.x.offset, t.y.offset, t.z.offset], origin);
        // The scale fits the largest y, 0.375 * 148 - 5 = 50.5 < 2^6, into 2^30.
        assert_eq!(t.y.scale, 2.0_f64.powi(-24));
        let err = read(Cursor::new(bytes.clone()), [0.0; 3]).unwrap_err();
        assert!(
            matches!(&err, Error::Value(m) if m.contains("origin near the data")),
            "{err}"
        );
        // Another origin near the data reads the same points shifted.
        let shifted = read(Cursor::new(bytes), [512_345.0, 5_402_311.0, 431.0]).unwrap();
        let expect: Vec<f32> = pc
            .positions()
            .as_slice()
            .unwrap()
            .chunks(3)
            .flat_map(|p| [p[0] + 0.67, p[1] + 0.25, p[2] + 0.5])
            .collect();
        for (a, b) in shifted.positions().as_slice().unwrap().iter().zip(&expect) {
            assert!((a - b).abs() < 2e-5, "{a} {b}");
        }
    }

    #[test]
    fn positions_are_exact_over_magnitudes() {
        let pos = vec![
            1e-7,
            -3.5,
            0.0,
            1234.567,
            1e-3,
            -7.25,
            -0.1,
            2e-30,
            9e6,
            f32::MIN_POSITIVE,
            0.0,
            -0.0,
        ];
        let pc = PointCloud::new(pos.clone()).unwrap();
        let back = round_trip(&pc, [0.0; 3], false);
        let got = back.positions().as_slice().unwrap();
        // Exact up to 128 times below the largest coordinate of an axis.
        let max = [1234.567_f32, 3.5, 9e6];
        for (i, (a, b)) in got.iter().zip(&pos).enumerate() {
            let tol = max[i % 3] / 2.0_f32.powi(30);
            assert!((a - b).abs() <= tol, "{i}: {a} {b}");
            if b.abs() >= max[i % 3] / 128.0 {
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn positions_from_a_64th_of_the_maximum_are_exact() {
        // Maximum 1234.5 < 2^11 gives the scale 2^-19, the f32 spacing in [16, 32).
        let fine = 12.0 + 2.0_f32.powi(-20);
        let pos = vec![
            1234.5, 1.0, 1.0, 19.3, 1.0, 1.0, -31.99, 1.0, 1.0, fine, 1.0, 1.0,
        ];
        let back = round_trip(&PointCloud::new(pos.clone()).unwrap(), [0.0; 3], false);
        let got = back.positions().as_slice().unwrap();
        assert_eq!(got[..9], pos[..9]);
        // Above 1/128 of the maximum, but finer than the scale: rounds by half the scale.
        assert_eq!((got[9] - fine).abs(), 2.0_f32.powi(-20));
    }

    #[test]
    fn gps_time_splits_exactly() {
        for t in [
            0.0,
            -1.5,
            1.234_567_891,
            604_799.999_999_999_9,
            1.4e9 + 0.123_456_7,
            -4e8 - 1e-9,
        ] {
            let (s, ns) = split_seconds(t).unwrap();
            assert!((0..NS_PER_S).contains(&ns), "{t}");
            let back = f64::from(s) + f64::from(ns) * 1e-9;
            assert!((back - t).abs() <= 5e-10 + t.abs() * f64::EPSILON, "{t}");
            if t.abs() > 1e7 {
                assert_eq!(back, t, "f64 has less than 1 ns resolution here");
            }
        }
        assert_eq!(split_seconds(2.5), Some((2, 500_000_000)));
        assert_eq!(split_seconds(-0.25), Some((-1, 750_000_000)));
        assert_eq!(split_seconds(3e9), None);
        assert_eq!(split_seconds(f64::NAN), None);
    }

    #[test]
    fn empty_cloud_round_trips() {
        let pc = without(&sample(0), &[]);
        for compress in [false, true] {
            assert_same(&round_trip(&pc, [0.0; 3], compress), &pc);
        }
    }

    #[test]
    fn rejects_values_las_cannot_hold() {
        let pc = sample(3);
        let fails = |pc: &PointCloud| write(Cursor::new(Vec::new()), pc, [0.0; 3], false);
        let mut normals = pc.clone();
        normals
            .set_attribute(
                PointCloud::NORMALS,
                Attribute::F32(Buffer::new(vec![0.0; 9], vec![3, 3]).unwrap()),
            )
            .unwrap();
        assert!(matches!(fails(&normals), Err(Error::Value(m)) if m.contains("normals")));
        for (name, bad) in [
            (INTENSITY, 65536),
            (INTENSITY, -1),
            (CLASSIFICATION, 256),
            (RETURN_NUMBER, 16),
            (NUMBER_OF_RETURNS, 16),
            (GPS_TIME_NS, NS_PER_S),
        ] {
            let mut p = pc.clone();
            p.set_attribute(name, ints(vec![0, bad, 0])).unwrap();
            assert!(matches!(fails(&p), Err(Error::Value(_))), "{name} {bad}");
        }
        let mut p = pc.clone();
        let f32s = |v: Vec<f32>| Attribute::F32(Buffer::new(v, vec![3]).unwrap());
        p.set_attribute(INTENSITY, f32s(vec![1.0, 2.5, 3.0]))
            .unwrap();
        assert!(matches!(fails(&p), Err(Error::Value(_))));
        p.set_attribute(INTENSITY, f32s(vec![1.0, 65535.0, 0.0]))
            .unwrap();
        let back = round_trip(&p, [0.0; 3], false);
        assert_eq!(back.attribute(INTENSITY), Some(&ints(vec![1, 65535, 0])));
        let gps_only = without(&pc, &[GPS_TIME_NS]);
        assert!(matches!(fails(&gps_only), Err(Error::Value(_))));
        let nan = PointCloud::new(vec![0.0, f32::NAN, 0.0]).unwrap();
        assert!(matches!(fails(&nan), Err(Error::Value(_))));
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        assert!(matches!(fails(&batch), Err(Error::Format(_))));
        assert!(matches!(
            write(Cursor::new(Vec::new()), &pc, [f64::NAN, 0.0, 0.0], false),
            Err(Error::Value(_))
        ));
    }

    #[test]
    fn malformed_files_return_errors() {
        let pc = sample(200);
        for compress in [false, true] {
            let valid = write(Cursor::new(Vec::new()), &pc, [0.0; 3], compress)
                .unwrap()
                .into_inner();
            for len in [0, 3, 100, 227, 400, valid.len() - 1] {
                let r = read(Cursor::new(valid[..len].to_vec()), [0.0; 3]);
                assert!(matches!(r, Err(Error::Format(_))), "{compress} {len}");
            }
            crate::io::tests::fuzz(&valid, |b| read(Cursor::new(b.to_vec()), [0.0; 3]));
            // An extended VLR claiming 100 GiB once made the las crate abort on allocation.
            let mut evlr = valid.clone();
            let end = u64::try_from(evlr.len()).unwrap();
            evlr[235..243].copy_from_slice(&end.to_le_bytes());
            evlr[243..247].copy_from_slice(&1_u32.to_le_bytes());
            evlr.extend_from_slice(&[0; 20]);
            evlr.extend_from_slice(&(100_u64 << 30).to_le_bytes());
            evlr.extend_from_slice(&[0; 32]);
            let r = read(Cursor::new(evlr), [0.0; 3]);
            assert!(matches!(r, Err(Error::Format(m)) if m.contains("extended VLR")));
        }
        assert!(matches!(
            read(Cursor::new(b"PLY\n".to_vec()), [0.0; 3]),
            Err(Error::Format(_))
        ));
    }
}
