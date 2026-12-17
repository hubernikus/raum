//! LAS and LAZ (`LASzip`); see [`crate::io`] for the attribute mapping and the origin.
//!
//! Written from the ASPRS LAS 1.4 R15 specification; LAZ point data is (de)compressed by
//! the `laz` crate.

use std::io::{Read, Seek, SeekFrom, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use laz::{
    LasZipDecompressor, LasZipError, LazDecompressor, LazItemRecordBuilder, LazVlr,
    ParLasZipCompressor, ParLasZipDecompressor,
};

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
/// Whole seconds of the adjusted standard GPS time (standard GPS time minus 1e9 s), i32.
///
/// A file whose global encoding marks its GPS times as adjusted standard time (bit 0) reads
/// them into this pair instead of [`GPS_TIME_S`] and [`GPS_TIME_NS`], which hold GPS week
/// time (seconds of the GPS week); writing a cloud with this pair sets the bit again.
pub const ADJUSTED_GPS_TIME_S: &str = "adjusted_gps_time_s";
/// Nanoseconds of the adjusted standard GPS time within its second; see
/// [`ADJUSTED_GPS_TIME_S`].
pub const ADJUSTED_GPS_TIME_NS: &str = "adjusted_gps_time_ns";

/// Points are read and written in chunks of about this many bytes, so that memory grows with
/// the data actually there, not with the point count a header claims; a buffer this size
/// stays in cache.
const LAS_CHUNK_BYTES: usize = 1 << 20;
/// LAZ chunks span several `LASzip` chunks (50000 points by default), which are
/// (de)compressed in parallel.
const LAZ_CHUNK_BYTES: usize = 1 << 24;

/// The LAS 1.4 header size; 1.0 to 1.2 headers are its first 227 bytes, 1.3 its first 235.
const HEADER_LEN: u16 = 375;
const VLR_HEADER_LEN: usize = 54;
const EVLR_HEADER_LEN: usize = 60;

/// Where a point format keeps the fields raum reads (R15, tables 7 to 17).
#[derive(Debug, Clone, Copy)]
struct Layout {
    len: usize,
    extended: bool,
    gps: Option<usize>,
    rgb: Option<usize>,
}

impl Layout {
    fn of(format: u8) -> Option<Self> {
        let (len, extended, gps, rgb) = match format {
            0 => (20, false, None, None),
            1 => (28, false, Some(20), None),
            2 => (26, false, None, Some(20)),
            3 => (34, false, Some(20), Some(28)),
            4 => (57, false, Some(20), None),
            5 => (63, false, Some(20), Some(28)),
            6 => (30, true, Some(22), None),
            7 => (36, true, Some(22), Some(30)),
            8 => (38, true, Some(22), Some(30)),
            9 => (59, true, Some(22), None),
            10 => (67, true, Some(22), Some(30)),
            _ => return None,
        };
        Some(Self {
            len,
            extended,
            gps,
            rgb,
        })
    }
}

/// The `N` bytes of `b` from `at`.
fn le<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    let mut out = [0; N];
    out.copy_from_slice(&b[at..at + N]);
    out
}

/// What reading needs from the header and the VLRs.
#[derive(Debug)]
struct Header {
    layout: Layout,
    record_len: usize,
    count: u64,
    point_offset: u64,
    scale: [f64; 3],
    offset: [f64; 3],
    /// Start and count of the extended VLRs.
    evlrs: (u64, u32),
    /// GPS times are adjusted standard time, not week time (global encoding bit 0).
    adjusted: bool,
    /// The `LASzip` VLR, and whether its compressor writes a chunk table.
    laz: Option<(LazVlr, bool)>,
}

impl Header {
    /// Reads the header and VLRs of a file of `file_len` bytes, `r` being at its start.
    fn read(r: &mut (impl Read + Seek), file_len: u64) -> Result<Self> {
        let mut h = Vec::with_capacity(usize::from(HEADER_LEN));
        r.by_ref().take(HEADER_LEN.into()).read_to_end(&mut h)?;
        if !h.starts_with(b"LASF") {
            return Err(format_error("not a LAS file (no LASF signature)"));
        }
        if h.len() < 227 {
            return Err(format_error("the LAS header ends early"));
        }
        let u16_at = |at| u16::from_le_bytes(le(&h, at));
        let u32_at = |at| u32::from_le_bytes(le(&h, at));
        let f64_at = |at| f64::from_le_bytes(le(&h, at));
        let (major, minor) = (h[24], h[25]);
        let min_len = match (major, minor) {
            (1, 0..=2) => 227,
            (1, 3) => 235,
            (1, 4) => usize::from(HEADER_LEN),
            _ => {
                return Err(format_error(format!(
                    "LAS {major}.{minor} is not supported"
                )));
            }
        };
        let header_size = usize::from(u16_at(94));
        let point_offset = u64::from(u32_at(96));
        if h.len() < min_len || header_size < min_len {
            return Err(format_error("the LAS header ends early"));
        }
        if point_offset < header_size as u64 || point_offset > file_len {
            return Err(format_error(format!(
                "the offset to the points, {point_offset}, is outside the file"
            )));
        }
        let format = h[104];
        // Bit 7 marks LASzip compression.
        let compressed = format & 0x80 != 0;
        let layout = Layout::of(format & 0x3F).ok_or_else(|| {
            format_error(format!("point format {} is not supported", format & 0x3F))
        })?;
        let record_len = usize::from(u16_at(105));
        if record_len < layout.len {
            return Err(format_error(format!(
                "a point record of {record_len} bytes is too short for point format {}",
                format & 0x3F
            )));
        }
        let legacy_count = u64::from(u32_at(107));
        let (count, evlrs) = if minor >= 4 {
            let count = u64::from_le_bytes(le(&h, 247));
            let count = if count == 0 { legacy_count } else { count };
            (count, (u64::from_le_bytes(le(&h, 235)), u32_at(243)))
        } else {
            (legacy_count, (0, 0))
        };
        let scale = [131, 139, 147].map(f64_at);
        let offset = [155, 163, 171].map(f64_at);
        if scale.iter().chain(&offset).any(|v| !v.is_finite()) {
            return Err(format_error("the scale and offset must be finite"));
        }
        let laz = if compressed {
            r.seek(SeekFrom::Start(header_size as u64))?;
            let vlrs = read_exact_vec(r, point_offset - header_size as u64)?;
            Some(laszip_vlr(&vlrs, u32_at(100))?)
        } else {
            None
        };
        Ok(Self {
            layout,
            record_len,
            count,
            point_offset,
            scale,
            offset,
            evlrs,
            // Bit 0 is defined since LAS 1.2; before, the field is reserved.
            adjusted: minor >= 2 && u16_at(6) & 1 != 0,
            laz,
        })
    }
}

/// The `LASzip` VLR among the `count` VLRs at the start of `vlrs` (R15, section 2.5), and
/// whether its compressor writes a chunk table (all but the point-wise one, type 1).
fn laszip_vlr(mut vlrs: &[u8], count: u32) -> Result<(LazVlr, bool)> {
    for _ in 0..count {
        let (head, rest) = vlrs
            .split_at_checked(VLR_HEADER_LEN)
            .ok_or_else(|| format_error("the VLRs run into the point data"))?;
        let len = usize::from(u16::from_le_bytes(le(head, 20)));
        let (data, rest) = rest
            .split_at_checked(len)
            .ok_or_else(|| format_error("the VLRs run into the point data"))?;
        let user_id = head[2..18].split(|&b| b == 0).next().unwrap_or_default();
        if user_id == LazVlr::USER_ID.as_bytes()
            && u16::from_le_bytes(le(head, 18)) == LazVlr::RECORD_ID
        {
            let vlr = LazVlr::from_buffer(data).map_err(laz_error)?;
            // The compressor type is the first field; `from_buffer` read at least that.
            return Ok((vlr, u16::from_le_bytes(le(data, 0)) != 1));
        }
        vlrs = rest;
    }
    Err(format_error("a compressed point format needs a LASzip VLR"))
}

/// Exactly `len` bytes of `r`, which the caller has checked to exist.
fn read_exact_vec(r: &mut impl Read, len: u64) -> Result<Vec<u8>> {
    let mut v = vec![0; usize::try_from(len).map_err(|_| format_error("too large"))?];
    r.read_exact(&mut v).map_err(io_error)?;
    Ok(v)
}

/// Fails unless each of the extended VLRs (R15, section 2.6) lies within the file.
fn check_evlrs(
    r: &mut (impl Read + Seek),
    (mut at, count): (u64, u32),
    file_len: u64,
) -> Result<()> {
    if at == 0 {
        return Ok(());
    }
    // Every EVLR takes at least its header, so the loop ends within the file.
    for _ in 0..count {
        let mut head = [0; EVLR_HEADER_LEN];
        let fits = at
            .checked_add(EVLR_HEADER_LEN as u64)
            .is_some_and(|end| end <= file_len);
        if fits {
            r.seek(SeekFrom::Start(at))?;
            r.read_exact(&mut head)?;
        }
        let len = u64::from_le_bytes(le(&head, 20));
        if !fits || len > file_len - at - EVLR_HEADER_LEN as u64 {
            return Err(format_error("an extended VLR is longer than the file"));
        }
        at += EVLR_HEADER_LEN as u64 + len;
    }
    Ok(())
}

/// Fails when the LAZ chunk table claims more chunks than there are bytes of point data.
///
/// `laz` decodes as many entries as the table claims (up to 2^32) from an arithmetic-coded
/// stream, in which a few megabytes of zeros decode into billions of entries; every chunk
/// takes at least one byte. Finds the table the way `laz` does: its offset is the i64 at the
/// start of the point data or, if that does not point past it, at the end of the file.
/// Leaves `r` at the start of the point data.
fn check_chunk_table(r: &mut (impl Read + Seek), point_offset: u64, file_len: u64) -> Result<()> {
    let mut i64_at = |at: u64| -> Result<Option<u64>> {
        let mut b = [0; 8];
        r.seek(SeekFrom::Start(at))?;
        r.read_exact(&mut b).map_err(io_error)?;
        // An offset at or before the point data means no offset.
        Ok(u64::try_from(i64::from_le_bytes(b))
            .ok()
            .filter(|&t| t > point_offset))
    };
    let table = match i64_at(point_offset)? {
        None => i64_at(file_len.saturating_sub(8))?,
        t => t,
    };
    if let Some(table) = table.filter(|t| t.checked_add(8).is_some_and(|end| end <= file_len)) {
        let mut b = [0; 4];
        r.seek(SeekFrom::Start(table + 4))?;
        r.read_exact(&mut b)?;
        let data = table.saturating_sub(point_offset.saturating_add(8));
        if u64::from(u32::from_le_bytes(b)) > data {
            return Err(format_error(
                "the LAZ chunk table has more chunks than the point data has bytes",
            ));
        }
    }
    r.seek(SeekFrom::Start(point_offset))?;
    Ok(())
}

/// A LAZ decompressor over `r`, which is at the start of the point data: parallel when the
/// file has a chunk table, else sequential (no table, or the old point-wise compressor).
fn decompressor<'a, R: Read + Seek + Send + Sync>(
    r: &'a mut R,
    vlr: LazVlr,
    point_offset: u64,
) -> Result<Box<dyn LazDecompressor + 'a>> {
    // Tried on a reborrow first: a failed attempt does not give `r` back.
    let parallel = ParLasZipDecompressor::new(&mut *r, vlr.clone()).is_ok();
    r.seek(SeekFrom::Start(point_offset))?;
    Ok(if parallel {
        Box::new(ParLasZipDecompressor::new(r, vlr).map_err(laz_error)?)
    } else {
        Box::new(LasZipDecompressor::new(r, vlr).map_err(laz_error)?)
    })
}

/// The columns read so far.
#[derive(Debug, Default)]
struct Columns {
    positions: Vec<f32>,
    intensity: Vec<i32>,
    class: Vec<i32>,
    ret: Vec<i32>,
    nret: Vec<i32>,
    colors: Vec<f32>,
    seconds: Vec<i32>,
    nanos: Vec<i32>,
}

impl Columns {
    fn reserve(&mut self, n: usize, layout: Layout) {
        self.positions.reserve(3 * n);
        for v in [
            &mut self.intensity,
            &mut self.class,
            &mut self.ret,
            &mut self.nret,
        ] {
            v.reserve(n);
        }
        if layout.rgb.is_some() {
            self.colors.reserve(3 * n);
        }
        if layout.gps.is_some() {
            self.seconds.reserve(n);
            self.nanos.reserve(n);
        }
    }

    /// Appends the points of the records in `buf`, positions relative to `origin`.
    fn decode(
        &mut self,
        buf: &[u8],
        h: &Header,
        origin: [f64; 3],
        tolerance_m: [f64; 3],
    ) -> Result<()> {
        let Layout {
            extended, gps, rgb, ..
        } = h.layout;
        for rec in buf.chunks_exact(h.record_len) {
            let raw = [0, 4, 8].map(|at| f64::from(i32::from_le_bytes(le(rec, at))));
            let file = [0, 1, 2].map(|k| raw[k] * h.scale[k] + h.offset[k]);
            self.positions.extend(relative(file, origin, tolerance_m)?);
            self.intensity.push(u16::from_le_bytes(le(rec, 12)).into());
            // Return number, number of returns and classification (R15, tables 7 and 13).
            let (ret, nret, class) = if extended {
                (rec[14] & 15, rec[14] >> 4, rec[16])
            } else {
                (rec[14] & 7, (rec[14] >> 3) & 7, rec[15] & 31)
            };
            self.ret.push(ret.into());
            self.nret.push(nret.into());
            self.class.push(class.into());
            if let Some(at) = gps {
                let t = f64::from_le_bytes(le(rec, at));
                let (s, ns) = split_seconds(t).ok_or_else(|| {
                    Error::Value(format!("GPS time {t} s is outside the i32 seconds range"))
                })?;
                self.seconds.push(s);
                self.nanos.push(ns);
            }
            if let Some(at) = rgb {
                for c in 0..3 {
                    let v = u16::from_le_bytes(le(rec, at + 2 * c));
                    self.colors.push(f32::from(v) / 65535.0);
                }
            }
        }
        Ok(())
    }
}

/// Fills a buffer with the next point records.
type Points<'a> = Box<dyn FnMut(&mut [u8]) -> Result<()> + 'a>;

/// Reads a LAS or LAZ file; positions are the file coordinates minus `origin`, in meters.
///
/// LAS 1.0 to 1.4 with point formats 0 to 10 are read; extra bytes and waveform data are
/// skipped. `r` is read from its beginning, where the offsets in a LAS file count from.
///
/// # Errors
/// [`Error::Value`] when `origin` is not finite or a coordinate moves by more than the larger
/// of half the file's resolution and 0.1 mm when rounded to f32 (pass an origin near the data),
/// or a GPS time is outside the i32 seconds range; [`Error::Format`] when the file is
/// malformed or ends early; [`Error::Io`] when reading fails.
pub fn read<R: Read + Seek + Send + Sync + 'static>(r: R, origin: [f64; 3]) -> Result<PointCloud> {
    check_finite_origin(origin)?;
    let mut r = r;
    let file_len = r.seek(SeekFrom::End(0))?;
    r.rewind()?;
    let mut h = Header::read(&mut r, file_len)?;
    check_evlrs(&mut r, h.evlrs, file_len)?;
    r.seek(SeekFrom::Start(h.point_offset))?;
    let tolerance_m = h.scale.map(|s| (s.abs() / 2.0).max(MAX_ROUNDING_M));
    let chunk_bytes = if h.laz.is_some() {
        LAZ_CHUNK_BYTES
    } else {
        LAS_CHUNK_BYTES
    };
    let chunk = (chunk_bytes / h.record_len).max(1);
    let mut cols = Columns::default();
    let mut points: Points<'_> = match h.laz.take() {
        None => {
            let bytes = h.count.checked_mul(h.record_len as u64);
            if bytes.is_none_or(|b| b > file_len - h.point_offset) {
                return Err(format_error(format!(
                    "{} points of {} bytes do not fit in the file",
                    h.count, h.record_len
                )));
            }
            cols.reserve(usize::try_from(h.count).unwrap_or(0), h.layout);
            Box::new(|out| r.read_exact(out).map_err(io_error))
        }
        Some((vlr, chunked)) => {
            if vlr.items_size() != h.record_len as u64 {
                return Err(format_error(
                    "the LASzip VLR and the header disagree on the point record length",
                ));
            }
            cols.reserve(
                usize::try_from(h.count).map_or(chunk, |n| n.min(chunk)),
                h.layout,
            );
            if chunked {
                check_chunk_table(&mut r, h.point_offset, file_len)?;
            }
            let mut d = decompressor(&mut r, vlr, h.point_offset)?;
            Box::new(move |out| d.decompress_many(out).map_err(laz_error))
        }
    };
    let mut buf = Vec::new();
    let mut left = h.count;
    while left > 0 {
        let k = usize::try_from(left).map_or(chunk, |left| left.min(chunk));
        buf.resize(k * h.record_len, 0);
        points(&mut buf)?;
        cols.decode(&buf, &h, origin, tolerance_m)?;
        left -= k as u64;
    }
    let n = cols.positions.len() / 3;
    let mut pc = PointCloud::new(cols.positions)?;
    let ints = |v: Vec<i32>| Buffer::new(v, vec![n]).map(Attribute::I32);
    pc.set_attribute(INTENSITY, ints(cols.intensity)?)?;
    pc.set_attribute(CLASSIFICATION, ints(cols.class)?)?;
    pc.set_attribute(RETURN_NUMBER, ints(cols.ret)?)?;
    pc.set_attribute(NUMBER_OF_RETURNS, ints(cols.nret)?)?;
    if h.layout.rgb.is_some() {
        let colors = Buffer::new(cols.colors, vec![n, 3]).map(Attribute::F32)?;
        pc.set_attribute(PointCloud::COLORS, colors)?;
    }
    if h.layout.gps.is_some() {
        let (s, ns) = gps_names(h.adjusted);
        pc.set_attribute(s, ints(cols.seconds)?)?;
        pc.set_attribute(ns, ints(cols.nanos)?)?;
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
    let extent = extent(pos)?;
    let scale = scales(extent);
    let extended = fields
        .class
        .as_ref()
        .is_some_and(|c| c.iter().any(|&v| v > 31))
        || [&fields.ret, &fields.nret]
            .iter()
            .any(|f| f.as_ref().is_some_and(|r| r.iter().any(|&v| v > 7)));
    let has_gps = fields.gps.is_some();
    let has_color = fields.colors.is_some();
    let format = match (extended, has_gps, has_color) {
        (true, _, false) => 6,
        (true, _, true) => 7,
        (false, false, false) => 0,
        (false, true, false) => 1,
        (false, false, true) => 2,
        (false, true, true) => 3,
    };
    let record_len = Layout::of(format).map_or(0, |l| l.len);
    let mut w = w;
    let laz = if compress {
        let items =
            LazItemRecordBuilder::default_for_point_format_id(format, 0).map_err(laz_error)?;
        let vlr = LazVlr::from_laz_items(items);
        let mut data = Vec::new();
        vlr.write_to(&mut data)?;
        Some((vlr, data))
    } else {
        None
    };
    let vlr_len = laz.as_ref().map(|(_, data)| data.len());
    w.write_all(&header(format, vlr_len, scale, origin, n, extent, &fields)?)?;
    let chunk_bytes = if compress {
        LAZ_CHUNK_BYTES
    } else {
        LAS_CHUNK_BYTES
    };
    let chunk = (chunk_bytes / record_len).max(1);
    let mut bytes = Vec::with_capacity(chunk.min(n) * record_len);
    let encode = |start: usize, bytes: &mut Vec<u8>| {
        bytes.clear();
        for i in start..n.min(start + chunk) {
            fields.record(i, pos, scale, extended, bytes);
        }
    };
    match laz {
        Some((vlr, data)) => {
            let mut head = [0; VLR_HEADER_LEN];
            head[2..2 + LazVlr::USER_ID.len()].copy_from_slice(LazVlr::USER_ID.as_bytes());
            head[18..20].copy_from_slice(&LazVlr::RECORD_ID.to_le_bytes());
            let len = u16::try_from(data.len()).map_err(|_| format_error("LASzip VLR too long"))?;
            head[20..22].copy_from_slice(&len.to_le_bytes());
            head[22..22 + LazVlr::DESCRIPTION.len()]
                .copy_from_slice(LazVlr::DESCRIPTION.as_bytes());
            w.write_all(&head)?;
            w.write_all(&data)?;
            let mut c = ParLasZipCompressor::new(&mut w, vlr).map_err(laz_error)?;
            for start in (0..n).step_by(chunk) {
                encode(start, &mut bytes);
                c.compress_many(&bytes)?;
            }
            c.done().map_err(laz_error)?;
        }
        None => {
            for start in (0..n).step_by(chunk) {
                encode(start, &mut bytes);
                w.write_all(&bytes)?;
            }
        }
    }
    Ok(w)
}

/// The LAS 1.4 header (R15, table 3) of `n` points within `[lo, hi]` with `fields`, and
/// one VLR of `vlr_len` bytes if given, the `LASzip` VLR of a compressed file.
fn header(
    format: u8,
    vlr_len: Option<usize>,
    scale: [f64; 3],
    origin: [f64; 3],
    n: usize,
    [lo, hi]: [[f32; 3]; 2],
    fields: &Fields<'_>,
) -> Result<[u8; HEADER_LEN as usize]> {
    let mut h = [0; HEADER_LEN as usize];
    let mut put = |at: usize, b: &[u8]| h[at..at + b.len()].copy_from_slice(b);
    let extended = format >= 6;
    let record_len = Layout::of(format).map_or(0, |l| l.len);
    put(0, b"LASF");
    // Global encoding: bit 0 for adjusted standard GPS time, and the WKT bit (4), which R15
    // requires for point formats 6 to 10.
    let encoding = u16::from(fields.adjusted) | u16::from(extended) << 4;
    put(6, &encoding.to_le_bytes());
    put(24, &[1, 4]);
    put(26, b"OTHER");
    put(58, b"raum");
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (year, day) = creation_date(now_s);
    put(90, &day.to_le_bytes());
    put(92, &year.to_le_bytes());
    put(94, &HEADER_LEN.to_le_bytes());
    let vlrs = vlr_len.map_or(0, |len| VLR_HEADER_LEN + len);
    let point_offset =
        u32::try_from(usize::from(HEADER_LEN) + vlrs).map_err(|_| format_error("VLRs too long"))?;
    put(96, &point_offset.to_le_bytes());
    put(100, &u32::from(vlr_len.is_some()).to_le_bytes());
    put(104, &[format | if vlr_len.is_some() { 0x80 } else { 0 }]);
    put(
        105,
        &u16::try_from(record_len).unwrap_or_default().to_le_bytes(),
    );
    let mut by_return = [0_u64; 15];
    for &r in fields.ret.as_deref().unwrap_or_default() {
        if let Some(c) = by_return.get_mut(usize::from(r).wrapping_sub(1)) {
            *c += 1;
        }
    }
    // The legacy counts stay 0 for point formats 6 to 10 and for more than 2^32 points.
    if let Ok(legacy) = u32::try_from(n).map(|n| if extended { 0 } else { n }) {
        put(107, &legacy.to_le_bytes());
        for (k, &c) in by_return[..5].iter().enumerate() {
            let c = if legacy == 0 {
                0
            } else {
                u32::try_from(c).unwrap_or(0)
            };
            put(111 + 4 * k, &c.to_le_bytes());
        }
    }
    for k in 0..3 {
        put(131 + 8 * k, &scale[k].to_le_bytes());
        put(155 + 8 * k, &origin[k].to_le_bytes());
        // The stored coordinates, as `record` rounds them; rounding keeps the order.
        let stored = |p: f32| (f64::from(p) / scale[k]).round() * scale[k] + origin[k];
        let (min, max) = if n == 0 {
            (0.0, 0.0)
        } else {
            (stored(lo[k]), stored(hi[k]))
        };
        put(179 + 16 * k, &max.to_le_bytes());
        put(187 + 16 * k, &min.to_le_bytes());
    }
    put(247, &(n as u64).to_le_bytes());
    for (k, c) in by_return.iter().enumerate() {
        put(255 + 8 * k, &c.to_le_bytes());
    }
    Ok(h)
}

/// The UTC year and day of the year (1 for January 1) of `secs` after the Unix epoch.
fn creation_date(secs: u64) -> (u16, u16) {
    let mut days = secs / 86_400;
    let mut year = 1970_u16;
    loop {
        let leap =
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
        let len = if leap { 366 } else { 365 };
        if days < len {
            return (year, u16::try_from(days).unwrap_or_default() + 1);
        }
        days -= len;
        year = match year.checked_add(1) {
            Some(y) => y,
            None => return (0, 0),
        };
    }
}

/// The values of the LAS fields of a cloud, checked to fit.
#[derive(Debug)]
struct Fields<'a> {
    intensity: Option<Vec<u16>>,
    class: Option<Vec<u8>>,
    ret: Option<Vec<u8>>,
    nret: Option<Vec<u8>>,
    gps: Option<(&'a [i32], &'a [i32])>,
    /// The GPS times are adjusted standard time ([`ADJUSTED_GPS_TIME_S`]).
    adjusted: bool,
    colors: Option<&'a [f32]>,
}

/// The attribute names of the seconds and nanoseconds of a GPS time.
fn gps_names(adjusted: bool) -> (&'static str, &'static str) {
    if adjusted {
        (ADJUSTED_GPS_TIME_S, ADJUSTED_GPS_TIME_NS)
    } else {
        (GPS_TIME_S, GPS_TIME_NS)
    }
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
                    ADJUSTED_GPS_TIME_S,
                    ADJUSTED_GPS_TIME_NS,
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
        let (gps, adjusted) = match (gps(cloud, false)?, gps(cloud, true)?) {
            (Some(_), Some(_)) => {
                return Err(Error::Value(format!(
                    "a LAS file holds GPS week time ({GPS_TIME_S}) or adjusted standard GPS \
                     time ({ADJUSTED_GPS_TIME_S}), not both"
                )));
            }
            (week, None) => (week, false),
            (None, adjusted) => (adjusted, true),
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
            adjusted,
            colors,
        })
    }

    /// Appends the point record of point `i` in the layout of LAS 1.4 point formats 0 to 3
    /// (legacy) or 6 and 7 (extended).
    fn record(&self, i: usize, pos: &[f32], scale: [f64; 3], extended: bool, out: &mut Vec<u8>) {
        // Assembled in place and appended once: per-field appends dominate the write time.
        let mut rec = [0; 36];
        for (k, scale) in scale.into_iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the scale fits every coordinate into 31 bits"
            )]
            let raw = (f64::from(pos[3 * i + k]) / scale).round() as i32;
            rec[4 * k..4 * k + 4].copy_from_slice(&raw.to_le_bytes());
        }
        let at = |v: &Option<Vec<u8>>| v.as_ref().map_or(0, |v| v[i]);
        let intensity = self.intensity.as_ref().map_or(0, |v| v[i]);
        rec[12..14].copy_from_slice(&intensity.to_le_bytes());
        let (ret, nret, class) = (at(&self.ret), at(&self.nret), at(&self.class));
        let gps = self
            .gps
            .map_or(0.0, |(s, ns)| f64::from(s[i]) + f64::from(ns[i]) * 1e-9);
        // Then: returns, flags, classification, user data, scan angle (i16), point source id,
        // GPS time (extended), or returns, classification, scan angle rank, user data, point
        // source id, GPS time if any (legacy); colors last.
        let mut len = if extended {
            rec[14] = ret | (nret << 4);
            rec[16] = class;
            rec[22..30].copy_from_slice(&gps.to_le_bytes());
            30
        } else {
            rec[14] = ret | (nret << 3);
            rec[15] = class;
            if self.gps.is_some() {
                rec[20..28].copy_from_slice(&gps.to_le_bytes());
                28
            } else {
                20
            }
        };
        if let Some(c) = self.colors {
            for v in &c[3 * i..3 * i + 3] {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to [0, 65535] first; NaN becomes 0"
                )]
                let v = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
                rec[len..len + 2].copy_from_slice(&v.to_le_bytes());
                len += 2;
            }
        }
        out.extend_from_slice(&rec[..len]);
    }
}

/// The seconds and nanoseconds of the week or, if `adjusted`, the adjusted standard GPS time
/// of `cloud`, checked.
fn gps(cloud: &PointCloud, adjusted: bool) -> Result<Option<(&[i32], &[i32])>> {
    let (s_name, ns_name) = gps_names(adjusted);
    match (cloud.attribute(s_name), cloud.attribute(ns_name)) {
        (None, None) => Ok(None),
        (Some(Attribute::I32(s)), Some(Attribute::I32(ns)))
            if s.shape().len() == 1 && ns.shape().len() == 1 =>
        {
            let ns = ns.as_slice()?;
            if ns.iter().any(|v| !(0..NS_PER_S).contains(v)) {
                return Err(Error::Value(format!(
                    "{ns_name} must be in [0, {NS_PER_S})"
                )));
            }
            Ok(Some((s.as_slice()?, ns)))
        }
        _ => Err(Error::Value(format!(
            "a GPS time needs both {s_name} and {ns_name} as i32 [N]"
        ))),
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

/// The smallest and largest coordinate per axis, `[0; 3]` for no points.
fn extent(pos: &[f32]) -> Result<[[f32; 3]; 2]> {
    if pos.iter().any(|p| !p.is_finite()) {
        return Err(Error::Value(
            "LAS cannot store positions that are NaN or infinite".into(),
        ));
    }
    if pos.is_empty() {
        return Ok([[0.0; 3]; 2]);
    }
    // All three axes in one pass: three independent min/max chains instead of strided folds.
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in pos.as_chunks::<3>().0 {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Ok([lo, hi])
}

/// Per axis, the power-of-two scale that fits the largest coordinate into 31 bits.
fn scales([lo, hi]: [[f32; 3]; 2]) -> [f64; 3] {
    [0, 1, 2].map(|k| {
        let max = f64::from(lo[k].abs().max(hi[k].abs()));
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
        2.0_f64.powi(e - 30)
    })
}

fn io_error(e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        format_error("the data ends early")
    } else {
        e.into()
    }
}

fn laz_error(e: LasZipError) -> Error {
    match e {
        LasZipError::IoError(e) => io_error(e),
        e => format_error(format!("LAZ: {e}")),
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
        let len = u64::try_from(bytes.len()).unwrap();
        let header = Header::read(&mut Cursor::new(bytes.clone()), len).unwrap();
        assert_eq!(header.offset, origin);
        // The scale fits the largest y, 0.375 * 148 - 5 = 50.5 < 2^6, into 2^30.
        assert_eq!(header.scale[1], 2.0_f64.powi(-24));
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

    fn bytes_of(pc: &PointCloud, compress: bool) -> Vec<u8> {
        write(Cursor::new(Vec::new()), pc, [0.0; 3], compress)
            .unwrap()
            .into_inner()
    }

    fn read_bytes(b: &[u8]) -> Result<PointCloud> {
        read(Cursor::new(b.to_vec()), [0.0; 3])
    }

    /// The uncompressed LAS 1.4 file `valid` as LAS 1.`minor` with point format `format`,
    /// each record followed by `pad` bytes (waveform fields and extra bytes the reader skips).
    fn repack(valid: &[u8], minor: u8, format: u8, pad: usize) -> Vec<u8> {
        let header_len = match minor {
            0..=2 => 227,
            3 => 235,
            _ => 375,
        };
        let record_len = usize::from(u16::from_le_bytes(le(valid, 105)));
        let offset = usize::try_from(u32::from_le_bytes(le(valid, 96))).unwrap();
        let n = u64::from_le_bytes(le(valid, 247));
        let mut out = valid[..header_len].to_vec();
        out[25] = minor;
        out[94..96].copy_from_slice(&u16::try_from(header_len).unwrap().to_le_bytes());
        out[96..100].copy_from_slice(&u32::try_from(header_len).unwrap().to_le_bytes());
        out[100..104].copy_from_slice(&0_u32.to_le_bytes());
        out[104] = format;
        let len = u16::try_from(record_len + pad).unwrap();
        out[105..107].copy_from_slice(&len.to_le_bytes());
        out[107..111].copy_from_slice(&u32::try_from(n).unwrap().to_le_bytes());
        for rec in valid[offset..].chunks(record_len) {
            out.extend_from_slice(rec);
            out.extend(std::iter::repeat_n(0xAB, pad));
        }
        out
    }

    #[test]
    fn reads_every_version_and_skips_padding_by_record_length() {
        let pc = sample(120);
        let legacy = bytes_of(&pc, false);
        assert_eq!(legacy[104], 3);
        let mut extended = pc.clone();
        let classes: Vec<i32> = (0..120).map(|i| i * 2).collect();
        extended
            .set_attribute(CLASSIFICATION, ints(classes))
            .unwrap();
        let extended_bytes = bytes_of(&extended, false);
        assert_eq!(extended_bytes[104], 7);
        for minor in 0..=4 {
            // Format 3 with 7 extra bytes; format 5 adds a 29-byte wave packet to it.
            assert_same(&read_bytes(&repack(&legacy, minor, 3, 7)).unwrap(), &pc);
            assert_same(
                &read_bytes(&repack(&legacy, minor, 5, 29 + 3)).unwrap(),
                &pc,
            );
            // Format 8 adds NIR to format 7, and 10 a wave packet to 8.
            let back = read_bytes(&repack(&extended_bytes, minor, 8, 2)).unwrap();
            assert_same(&back, &extended);
            let back = read_bytes(&repack(&extended_bytes, minor, 10, 31 + 5)).unwrap();
            assert_same(&back, &extended);
        }
        // Format 1 without colors and format 6 without colors read the shared fields alike.
        let no_rgb = without(&pc, &[PointCloud::COLORS]);
        assert_same(&read_bytes(&repack(&legacy, 2, 1, 6)).unwrap(), &no_rgb);
        assert_same(
            &read_bytes(&repack(&legacy, 4, 4, 6 + 29)).unwrap(),
            &no_rgb,
        );
        let ext_no_rgb = without(&extended, &[PointCloud::COLORS]);
        assert_same(
            &read_bytes(&repack(&extended_bytes, 4, 6, 6)).unwrap(),
            &ext_no_rgb,
        );
        assert_same(
            &read_bytes(&repack(&extended_bytes, 4, 9, 6 + 29)).unwrap(),
            &ext_no_rgb,
        );
        let plain = without(&pc, &[PointCloud::COLORS, GPS_TIME_S, GPS_TIME_NS]);
        assert_same(&read_bytes(&repack(&legacy, 1, 0, 14)).unwrap(), &plain);
        let rgb_only = without(&pc, &[GPS_TIME_S, GPS_TIME_NS]);
        // Format 2 keeps RGB at byte 20, where format 3 has the GPS time; check the layout by
        // moving the colors there.
        let mut f2 = repack(&legacy, 2, 2, 0);
        let start = 227;
        for rec in f2[start..].chunks_mut(34) {
            rec.copy_within(28..34, 20);
        }
        assert_same(&read_bytes(&f2).unwrap(), &rgb_only);
    }

    #[test]
    fn hostile_headers_return_errors() {
        let pc = sample(200);
        for compress in [false, true] {
            let valid = bytes_of(&pc, compress);
            let set = |at: usize, v: &[u8]| {
                let mut b = valid.clone();
                b[at..at + v.len()].copy_from_slice(v);
                b
            };
            let format = |b: &[u8]| matches!(read_bytes(b), Err(Error::Format(_)));
            for len in 0..400 {
                assert!(format(&valid[..len]), "{compress} truncated to {len}");
            }
            // Point counts beyond the data, up to u64::MAX.
            for count in [201, 1 << 32, 1 << 40, u64::MAX] {
                assert!(
                    format(&set(247, &count.to_le_bytes())),
                    "{compress} {count}"
                );
            }
            // A record length shorter than point format 3 needs, or zero.
            for len in [0_u16, 1, 19, 33] {
                assert!(format(&set(105, &len.to_le_bytes())), "{compress} {len}");
            }
            // An offset to the points past the end of the file, or inside the header.
            for offset in [u32::MAX, u32::try_from(valid.len()).unwrap() + 1, 0, 374] {
                assert!(
                    format(&set(96, &offset.to_le_bytes())),
                    "{compress} {offset}"
                );
            }
            assert!(format(&set(104, &[0xB | if compress { 0x80 } else { 0 }])));
            assert!(format(&set(24, &[2])));
            assert!(format(&set(25, &[5])));
            assert!(format(&set(94, &100_u16.to_le_bytes())));
            assert!(format(&set(131, &f64::NAN.to_le_bytes())));
            // EVLRs past the end of the file, many of them, or starting inside it with a
            // length that overflows.
            let end = u64::try_from(valid.len()).unwrap();
            let mut evlrs = set(235, &(end + 1).to_le_bytes());
            evlrs[243..247].copy_from_slice(&1_u32.to_le_bytes());
            assert!(format(&evlrs));
            let mut evlrs = set(235, &(end - 60).to_le_bytes());
            evlrs[243..247].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(format(&evlrs));
            let mut evlrs = set(235, &400_u64.to_le_bytes());
            evlrs[243..247].copy_from_slice(&1_u32.to_le_bytes());
            evlrs[420..428].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(format(&evlrs));
        }
        // A compressed file whose VLRs run into the points or that has no LASzip VLR.
        let laz = bytes_of(&pc, true);
        let mut long = laz.clone();
        long[375 + 20..375 + 22].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(matches!(read_bytes(&long), Err(Error::Format(m)) if m.contains("VLRs")));
        let mut none = laz.clone();
        none[100..104].copy_from_slice(&0_u32.to_le_bytes());
        assert!(matches!(read_bytes(&none), Err(Error::Format(m)) if m.contains("LASzip")));
        let mut flag = bytes_of(&pc, false);
        flag[104] |= 0x80;
        assert!(matches!(read_bytes(&flag), Err(Error::Format(m)) if m.contains("LASzip")));
    }

    #[test]
    fn header_matches_the_spec() {
        let pc = sample(300);
        for compress in [false, true] {
            let b = bytes_of(&pc, compress);
            let u32_at = |at| u32::from_le_bytes(le(&b, at));
            let u64_at = |at| u64::from_le_bytes(le(&b, at));
            let f64_at = |at| f64::from_le_bytes(le(&b, at));
            assert_eq!(&b[..4], b"LASF");
            assert_eq!(b[24..26], [1, 4]);
            assert_eq!(u16::from_le_bytes(le(&b, 94)), 375);
            assert_eq!(b[104], 3 | if compress { 0x80 } else { 0 });
            assert_eq!(u16::from_le_bytes(le(&b, 105)), 34);
            assert_eq!(u32_at(107), 300);
            assert_eq!(u64_at(247), 300);
            // Return numbers cycle through 0 to 7; return 0 counts nowhere.
            let by_return: Vec<u64> = (0..15).map(|k| u64_at(255 + 8 * k)).collect();
            let mut expect = vec![0; 15];
            expect[..7].copy_from_slice(&[38, 38, 38, 37, 37, 37, 37]);
            assert_eq!(by_return, expect);
            let legacy: Vec<_> = (0..5).map(|k| u32_at(111 + 4 * k)).collect();
            assert_eq!(legacy, [38, 38, 38, 37, 37]);
            let pos = pc.positions().as_slice().unwrap();
            for k in 0..3 {
                let axis = pos.iter().skip(k).step_by(3).map(|&p| f64::from(p));
                let max = axis.clone().fold(f64::MIN, f64::max);
                let min = axis.fold(f64::MAX, f64::min);
                assert_eq!([f64_at(179 + 16 * k), f64_at(187 + 16 * k)], [max, min]);
            }
            let point_offset = u32_at(96);
            assert_eq!(point_offset, if compress { 375 + 54 + 52 } else { 375 });
            if compress {
                assert_eq!(u32_at(100), 1);
                assert_eq!(&b[377..391], b"laszip encoded");
            } else {
                assert_eq!(b.len(), 375 + 300 * 34);
            }
        }
        let mut extended = sample(10);
        extended
            .set_attribute(CLASSIFICATION, ints(vec![40; 10]))
            .unwrap();
        let b = bytes_of(&extended, false);
        assert_eq!(b[104], 7);
        // R15: the WKT bit is set and the legacy counts are 0 for point formats 6 to 10.
        assert_eq!(u16::from_le_bytes(le(&b, 6)), 16);
        assert!(b[107..131].iter().all(|&v| v == 0));
        assert_eq!(u64::from_le_bytes(le(&b, 247)), 10);
    }

    #[test]
    fn creation_dates() {
        assert_eq!(creation_date(0), (1970, 1));
        assert_eq!(creation_date(86_399), (1970, 1));
        assert_eq!(creation_date(365 * 86_400), (1971, 1));
        // 2024-12-31 (leap year) and 2026-12-17.
        assert_eq!(creation_date(1_735_603_200), (2024, 366));
        assert_eq!(creation_date(1_797_465_600 + 86_399), (2026, 351));
        assert_eq!(creation_date(u64::MAX), (0, 0));
    }

    #[test]
    fn laz_is_identical_across_thread_counts() {
        // More than one 50000-point LAZ chunk, so the chunks are compressed in parallel.
        let n = 120_000;
        let pos = (0..3 * n)
            .map(|i: usize| f32::from(u16::try_from(i % 4099).unwrap()) * 0.125)
            .collect();
        let mut pc = PointCloud::new(pos).unwrap();
        let intensity = (0..n).map(|i| i32::try_from(i % 65_536).unwrap()).collect();
        pc.set_attribute(INTENSITY, ints(intensity)).unwrap();
        for name in [CLASSIFICATION, RETURN_NUMBER, NUMBER_OF_RETURNS] {
            pc.set_attribute(name, ints(vec![0; n])).unwrap();
        }
        let at = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let b = bytes_of(&pc, true);
                (read_bytes(&b).unwrap(), b)
            })
        };
        let (one, bytes) = at(1);
        assert_same(&one, &pc);
        let (four, four_bytes) = at(4);
        assert_eq!(bytes[..90], four_bytes[..90]);
        assert_eq!(
            bytes[94..],
            four_bytes[94..],
            "only the creation date may differ"
        );
        assert_same(&four, &pc);
    }

    #[test]
    fn reads_point_wise_laz() {
        // The point-wise compressor of LASzip 1.x has no chunks and no chunk table; its stream
        // is that of a single chunk of the chunked compressor.
        let pc = sample(200);
        let laz = bytes_of(&pc, true);
        let offset = usize::try_from(u32::from_le_bytes(le(&laz, 96))).unwrap();
        let table = usize::try_from(i64::from_le_bytes(le(&laz, offset))).unwrap();
        let mut point_wise = laz[..offset].to_vec();
        point_wise.extend_from_slice(&laz[offset + 8..table]);
        // The compressor type is the first field of the LASzip VLR data.
        assert_eq!(u16::from_le_bytes(le(&point_wise, 375 + 54)), 2);
        point_wise[375 + 54..375 + 56].copy_from_slice(&1_u16.to_le_bytes());
        assert_same(&read_bytes(&point_wise).unwrap(), &pc);
    }

    #[test]
    fn chunk_table_claims_are_bounded_by_the_data() {
        let pc = sample(200);
        let laz = bytes_of(&pc, true);
        let offset = usize::try_from(u32::from_le_bytes(le(&laz, 96))).unwrap();
        let table = usize::try_from(i64::from_le_bytes(le(&laz, offset))).unwrap();
        // 2^32 - 1 chunks over 2 MiB of zeros once decoded into tens of GB of table entries.
        let mut bomb = laz[..table + 4].to_vec();
        bomb.extend_from_slice(&u32::MAX.to_le_bytes());
        bomb.extend(std::iter::repeat_n(0, 1 << 21));
        let r = read_bytes(&bomb);
        assert!(matches!(&r, Err(Error::Format(m)) if m.contains("chunk table")));
        // Also when the offset is only found at the end of the file.
        let data = u32::try_from(table - offset - 8).unwrap();
        let mut at_end = laz[..table + 4].to_vec();
        at_end.extend_from_slice(&(data + 1).to_le_bytes());
        at_end.extend_from_slice(&laz[table + 8..]);
        at_end.extend_from_slice(&laz[offset..offset + 8]);
        at_end[offset..offset + 8].copy_from_slice(&(-1_i64).to_le_bytes());
        let r = read_bytes(&at_end);
        assert!(matches!(&r, Err(Error::Format(m)) if m.contains("chunk table")));
        // The bound itself does not reject a valid table found at the end.
        let mut valid_end = laz.clone();
        valid_end.extend_from_slice(&laz[offset..offset + 8]);
        valid_end[offset..offset + 8].copy_from_slice(&(-1_i64).to_le_bytes());
        assert_same(&read_bytes(&valid_end).unwrap(), &pc);
    }

    #[test]
    fn gps_time_type_bit_is_ignored_before_las_1_2() {
        let pc = without(&sample(20), &[PointCloud::COLORS]);
        let mut b = bytes_of(&pc, false);
        b[6] |= 1;
        assert_eq!(b[104], 1);
        assert_same(&read_bytes(&repack(&b, 1, 1, 0)).unwrap(), &pc);
        let back = read_bytes(&repack(&b, 2, 1, 0)).unwrap();
        assert!(back.attribute(ADJUSTED_GPS_TIME_S).is_some());
    }

    #[test]
    fn gps_time_type_survives_round_trips() {
        let pc = sample(30);
        let mut adjusted = without(&pc, &[GPS_TIME_S, GPS_TIME_NS]);
        for (week, adj) in [
            (GPS_TIME_S, ADJUSTED_GPS_TIME_S),
            (GPS_TIME_NS, ADJUSTED_GPS_TIME_NS),
        ] {
            adjusted
                .set_attribute(adj, pc.attribute(week).unwrap().clone())
                .unwrap();
        }
        let mut extended = adjusted.clone();
        extended
            .set_attribute(CLASSIFICATION, ints(vec![200; 30]))
            .unwrap();
        for compress in [false, true] {
            for (cloud, encoding) in [(&pc, 0), (&adjusted, 1), (&extended, 1 | 16)] {
                let b = bytes_of(cloud, compress);
                assert_eq!(u16::from_le_bytes(le(&b, 6)), encoding);
                assert_same(&read_bytes(&b).unwrap(), cloud);
            }
        }
        // The bit alone decides the names a file reads into.
        let mut b = bytes_of(&pc, false);
        b[6] |= 1;
        assert_same(&read_bytes(&b).unwrap(), &adjusted);
        let mut both = pc.clone();
        both.set_attribute(ADJUSTED_GPS_TIME_S, ints(vec![0; 30]))
            .unwrap();
        both.set_attribute(ADJUSTED_GPS_TIME_NS, ints(vec![0; 30]))
            .unwrap();
        let r = write(Cursor::new(Vec::new()), &both, [0.0; 3], false);
        assert!(matches!(r, Err(Error::Value(m)) if m.contains("not both")));
        let half = without(&adjusted, &[ADJUSTED_GPS_TIME_NS]);
        let r = write(Cursor::new(Vec::new()), &half, [0.0; 3], false);
        assert!(matches!(r, Err(Error::Value(m)) if m.contains(ADJUSTED_GPS_TIME_NS)));
    }
}
