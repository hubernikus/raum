//! Reading and writing point clouds as PLY, PCD, LAS and LAZ, and reading E57.
//!
//! [`read`] and [`write()`] pick the format by the file extension (`.ply`, `.pcd`, `.las`,
//! `.laz` or `.e57`, any case); [`ply`] and [`pcd`] read from any [`Read`] and write to any
//! [`Write`], [`las`] and [`e57`] need [`Seek`](std::io::Seek) too.
//! Files come from outside, so every count and size in a header is checked against the data
//! that is actually there before anything is allocated from it; malformed files return
//! [`Error::Format`], never a panic.
//!
//! # Formats
//! - PLY: ascii, binary little and big endian.
//!   Only the `vertex` element is read; other elements such as faces, list properties
//!   included, are checked for size and skipped.
//!   Writing produces binary little endian or ascii.
//! - PCD: ascii, binary and `binary_compressed` (LZF).
//!   Organized clouds (`HEIGHT` > 1) are read as `WIDTH * HEIGHT` flat points in row order,
//!   and points with NaN coordinates are kept, so indices still map to pixels.
//!   `VIEWPOINT` is ignored; padding fields named `_` are skipped.
//!   Writing produces binary or ascii with `HEIGHT 1`.
//! - LAS 1.0 to 1.4 and LAZ, through the `las` and `laz` crates, every point format.
//!   Writing produces LAS 1.4 with point format 0 to 3, or 6 and 7 when needed; see
//!   [`las::write`]. Waveforms, extra bytes and fields not listed below are not read.
//! - E57, through the `e57` crate: every scan becomes one cloud of a batch with its pose
//!   applied; see [`e57::read`]. Images and fields not listed below are not read.
//!
//! # Attribute mapping
//! | raum | PLY | PCD |
//! |---|---|---|
//! | positions | `x y z`, any type | `x y z`, any type |
//! | [`PointCloud::NORMALS`] | `nx ny nz`, any type | `normal_x normal_y normal_z`, any type |
//! | [`PointCloud::COLORS`] | `red green blue`: `uchar` / 255, `ushort` / 65535, floats as is, other integers / 255; written as `uchar` | `rgb` or `rgba`, packed `0x00RRGGBB` in a 4-byte `F` or `U` field, alpha dropped; written as `rgb F 4` |
//! | [`PointCloud::LABELS`] | `label`, integer type up to 32 bits; written as `int` | `label`, integer type up to 4 bytes; written as `U 4` |
//! | user attribute `<name>` | any other scalar property `<name>`, shape `[N]` | any other field `<name>`, shape `[N]` for `COUNT 1`, else `[N, COUNT]`; `covariances` with `COUNT 9` is `[N, 3, 3]` |
//!
//! | raum | LAS / LAZ | E57 |
//! |---|---|---|
//! | positions | `X Y Z` with scale and offset, minus the origin | `cartesianX/Y/Z`, or spherical converted, with the scan pose applied, minus the origin |
//! | [`PointCloud::COLORS`] | `Red Green Blue` / 65535; written rounded to 16 bits | `colorRed/Green/Blue` scaled by the color limits to [0, 1]; NaN where invalid |
//! | `intensity` | `Intensity`, i32 | `intensity` as stored, f32; NaN where invalid |
//! | `classification`, `return_number`, `number_of_returns` | the fields of those names, i32 | – |
//! | `gps_time_s`, `gps_time_ns` | `GPS Time` as whole seconds and nanoseconds, i32 each | – |
//! | `row`, `column` | – | `rowIndex`, `columnIndex`, i32 |
//!
//! Positions, normals and float attributes are stored as f32, so f64 values of PLY and PCD
//! lose precision (absolute timestamps in particular).
//! User attributes are i32 for integer types up to 32 bits (`uint`/`U 4` values above
//! `i32::MAX` keep their bits and read as negative) and f32 for everything else.
//! Writing gives i32 attributes the type `int`/`I 4` and f32 ones `float`/`F 4`.
//! A user attribute with more than one value per point, [`PointCloud::COVARIANCES`] included,
//! is written as one PCD field with that `COUNT`, or as PLY properties `<name>_0`,
//! `<name>_1`, ... in row-major order, which read back as separate attributes.
//! Colors are quantized to 8 bits when written, as in `Open3D` and PCL.
//!
//! # Large coordinates
//! LAS and E57 store f64 coordinates, often georeferenced (UTM northings near 5e6 m), where
//! f32 has a spacing of 0.5 m.
//! Reading subtracts an origin in f64 before rounding to f32 ([`read_with_origin`]; [`read`]
//! uses 0) and fails with [`Error::Value`] instead of losing precision: when rounding moves a
//! coordinate by more than 0.1 mm, or by more than half the resolution of a LAS file if that
//! is coarser. The error suggests an origin near the data.
//! [`write_with_origin`] adds the origin back as the LAS header offset.
//! GPS times, f64 seconds, are split into two i32 attributes kept to 1 ns, finer than f64
//! itself holds for current GPS times.
//! LAS fields always exist, so reading a LAS file always gives `intensity`,
//! `classification`, `return_number` and `number_of_returns`, zero when not recorded.
//! Writing LAS fails for attributes it has no field for, such as normals, rather than
//! dropping them, and for values that do not fit their field: integers out of range, or f32
//! values that are not whole numbers.
//!
//! # Meshes
//! [`read_mesh`] and [`write_mesh`] read and write a [`TriangleMesh`] as `.ply`, `.stl` or
//! `.obj`, any case.
//! They are separate from [`read`] and [`write()`], which keep returning and taking a
//! [`PointCloud`] for every file, faces or not, so that the result type is known before the
//! file is opened; [`read`] of a PLY mesh gives its vertices.
//! - PLY: the vertices as for point clouds, plus the `vertex_indices` lists of the `face`
//!   element; see [`ply::read_mesh`].
//! - STL: binary and ascii; see [`stl`].
//! - OBJ: positions, colors, normals and faces; see [`obj`].
//!
//! Polygons are split into triangle fans.

pub mod e57;
pub mod las;
pub mod obj;
pub mod pcd;
pub mod ply;
pub mod stl;

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::{Attribute, Buffer, Error, PointCloud, Result};
use crate::mesh::TriangleMesh;

/// Reads the point cloud at `path`, a `.ply`, `.pcd`, `.las`, `.laz` or `.e57` file.
///
/// # Errors
/// [`Error::Io`] when the file cannot be read, [`Error::Format`] when the extension is
/// unknown or the file is malformed, as described for [`ply::read`], [`pcd::read`],
/// [`las::read`] and [`e57::read`]; [`Error::Value`] when coordinates of a LAS or E57 file need
/// an origin, see [`read_with_origin`].
pub fn read(path: impl AsRef<Path>) -> Result<PointCloud> {
    read_kind(path.as_ref(), [0.0; 3])
}

/// Reads the LAS, LAZ or E57 file at `path` with positions relative to `origin`, in meters.
///
/// # Errors
/// As [`read`], and [`Error::Value`] for a PLY or PCD file, whose positions have no origin.
pub fn read_with_origin(path: impl AsRef<Path>, origin: [f64; 3]) -> Result<PointCloud> {
    let path = path.as_ref();
    if matches!(kind(path)?, Kind::Ply | Kind::Pcd) {
        return Err(no_origin());
    }
    read_kind(path, origin)
}

fn read_kind(path: &Path, origin: [f64; 3]) -> Result<PointCloud> {
    let kind = kind(path)?;
    let file = File::open(path)?;
    match kind {
        Kind::Ply => ply::read(file),
        Kind::Pcd => pcd::read(file),
        Kind::Las | Kind::Laz => las::read(BufReader::new(file), origin),
        Kind::E57 => e57::read(BufReader::new(file), origin),
    }
}

/// Writes `cloud` to `path` as binary PLY, PCD, LAS or LAZ, chosen by the extension.
///
/// # Errors
/// [`Error::Format`] when the extension is unknown or `.e57`, or the cloud cannot be written,
/// as described for [`ply::write`], [`pcd::write`] and [`las::write`]; [`Error::Value`] for
/// values LAS cannot hold; [`Error::Io`] when writing fails.
pub fn write(path: impl AsRef<Path>, cloud: &PointCloud) -> Result<()> {
    write_as(path.as_ref(), cloud, Encoding::Binary, None)
}

/// Writes `cloud` to `path` as ascii PLY or PCD, chosen by the extension.
///
/// # Errors
/// As [`write()`], and [`Error::Format`] for LAS and LAZ, which have no ascii encoding.
pub fn write_ascii(path: impl AsRef<Path>, cloud: &PointCloud) -> Result<()> {
    write_as(path.as_ref(), cloud, Encoding::Ascii, None)
}

/// Writes `cloud` to `path` as LAS or LAZ with positions plus `origin` as the file
/// coordinates; see [`las::write`].
///
/// # Errors
/// As [`write()`], and [`Error::Value`] for a PLY or PCD file, whose positions have no origin.
pub fn write_with_origin(
    path: impl AsRef<Path>,
    cloud: &PointCloud,
    origin: [f64; 3],
) -> Result<()> {
    write_as(path.as_ref(), cloud, Encoding::Binary, Some(origin))
}

fn write_as(
    path: &Path,
    cloud: &PointCloud,
    encoding: Encoding,
    origin: Option<[f64; 3]>,
) -> Result<()> {
    let kind = kind(path)?;
    match kind {
        Kind::E57 => return Err(format_error("raum reads E57 files but does not write them")),
        Kind::Las | Kind::Laz if encoding == Encoding::Ascii => {
            return Err(format_error("LAS and LAZ have no ascii encoding"));
        }
        Kind::Ply | Kind::Pcd if origin.is_some() => return Err(no_origin()),
        _ => {}
    }
    replace(path, |mut w| {
        match kind {
            Kind::Ply => ply::write(&mut w, cloud, encoding)?,
            Kind::Pcd => pcd::write(&mut w, cloud, encoding)?,
            _ => w = las::write(w, cloud, origin.unwrap_or_default(), kind == Kind::Laz)?,
        }
        Ok(w)
    })
}

/// Replaces the file at `path` with what `write` writes, through a temporary file.
fn replace(
    path: &Path,
    write: impl FnOnce(BufWriter<File>) -> Result<BufWriter<File>>,
) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // Through a symlink to its target, so that the rename below keeps the link.
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = target.with_file_name(format!(".{name}.{}.{id}.tmp", std::process::id()));
    // A failure halfway, such as a full disk, leaves an existing file as it was.
    let written = (|| {
        let w = write(BufWriter::new(File::create_new(&tmp)?))?;
        let file = w
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        if let Ok(old) = std::fs::metadata(&target) {
            file.set_permissions(old.permissions())?;
        }
        file.sync_all()?;
        std::fs::rename(&tmp, &target)?;
        Ok(())
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Reads the triangle mesh at `path`, a `.ply`, `.stl` or `.obj` file.
///
/// # Errors
/// [`Error::Io`] when the file cannot be read, [`Error::Format`] when the extension is
/// unknown or the file is malformed, as described for [`ply::read_mesh`], [`stl::read`] and
/// [`obj::read`].
pub fn read_mesh(path: impl AsRef<Path>) -> Result<TriangleMesh> {
    let path = path.as_ref();
    let ext = mesh_extension(path)?;
    let file = File::open(path)?;
    match ext {
        "ply" => ply::read_mesh(file),
        "stl" => stl::read(file),
        _ => obj::read(file),
    }
}

/// Writes `mesh` to `path` as binary PLY, binary STL or OBJ, chosen by the extension.
///
/// # Errors
/// [`Error::Format`] when the extension is unknown or the mesh cannot be written, as
/// described for [`ply::write_mesh`], [`stl::write`] and [`obj::write`]; [`Error::Io`] when
/// writing fails.
pub fn write_mesh(path: impl AsRef<Path>, mesh: &TriangleMesh) -> Result<()> {
    write_mesh_as(path.as_ref(), mesh, Encoding::Binary)
}

/// Writes `mesh` to `path` as ascii PLY, ascii STL or OBJ, chosen by the extension.
///
/// # Errors
/// As [`write_mesh`].
pub fn write_mesh_ascii(path: impl AsRef<Path>, mesh: &TriangleMesh) -> Result<()> {
    write_mesh_as(path.as_ref(), mesh, Encoding::Ascii)
}

fn write_mesh_as(path: &Path, mesh: &TriangleMesh, encoding: Encoding) -> Result<()> {
    let ext = mesh_extension(path)?;
    replace(path, |mut w| {
        match ext {
            "ply" => ply::write_mesh(&mut w, mesh, encoding)?,
            "stl" => stl::write(&mut w, mesh, encoding)?,
            _ => obj::write(&mut w, mesh)?,
        }
        Ok(w)
    })
}

fn mesh_extension(path: &Path) -> Result<&'static str> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    ["ply", "stl", "obj"]
        .into_iter()
        .find(|&e| ext.as_deref() == Some(e))
        .ok_or_else(|| {
            Error::Format(format!(
                "{} has no .ply, .stl or .obj extension",
                path.display()
            ))
        })
}

fn no_origin() -> Error {
    Error::Value("an origin applies only to LAS, LAZ and E57 files".into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ply,
    Pcd,
    Las,
    Laz,
    E57,
}

fn kind(path: &Path) -> Result<Kind> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("ply") => Ok(Kind::Ply),
        Some("pcd") => Ok(Kind::Pcd),
        Some("las") => Ok(Kind::Las),
        Some("laz") => Ok(Kind::Laz),
        Some("e57") => Ok(Kind::E57),
        _ => Err(Error::Format(format!(
            "{} has no .ply, .pcd, .las, .laz or .e57 extension",
            path.display()
        ))),
    }
}

/// Rounding coordinates to f32 by up to this much is no loss: it is an order of magnitude
/// below the ranging noise of terrestrial and airborne laser scanners.
const MAX_ROUNDING_M: f64 = 1e-4;

fn check_finite_origin(origin: [f64; 3]) -> Result<()> {
    if origin.iter().all(|o| o.is_finite()) {
        Ok(())
    } else {
        Err(Error::Value(format!("origin {origin:?} is not finite")))
    }
}

/// `p - origin` as f32, or [`Error::Value`] when rounding moves a coordinate by more than
/// its `tolerance_m`.
fn relative(p: [f64; 3], origin: [f64; 3], tolerance_m: [f64; 3]) -> Result<[f32; 3]> {
    let mut out = [0.0; 3];
    for k in 0..3 {
        let v = p[k] - origin[k];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the rounding is checked right after"
        )]
        let f = v as f32;
        if (f64::from(f) - v).abs() > tolerance_m[k] {
            return Err(Error::Value(format!(
                "coordinate {} m minus the origin {} m rounds to f32 by more than {} m; read \
                 with an origin near the data, such as [{:.0}, {:.0}, {:.0}]",
                p[k], origin[k], tolerance_m[k], p[0], p[1], p[2]
            )));
        }
        out[k] = f;
    }
    Ok(out)
}

/// How a file stores its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Encoding {
    /// Little-endian binary.
    #[default]
    Binary,
    /// Text.
    Ascii,
}

fn format_error(msg: impl Into<String>) -> Error {
    Error::Format(msg.into())
}

const MAX_HEADER_BYTES: u64 = 1 << 20;

/// The trimmed header lines up to and including the first one for which `last` is true,
/// then the rest of the input.
fn split_header(r: impl Read, last: impl Fn(&str) -> bool) -> Result<(Vec<String>, Vec<u8>)> {
    let mut r = BufReader::new(r);
    let mut lines = Vec::new();
    let mut budget = MAX_HEADER_BYTES;
    loop {
        let mut buf = Vec::new();
        let n = r.by_ref().take(budget).read_until(b'\n', &mut buf)?;
        if !buf.ends_with(b"\n") {
            return Err(format_error(
                "the header ends early or is longer than 1 MiB",
            ));
        }
        budget -= n as u64;
        let line = std::str::from_utf8(&buf)
            .map_err(|_| format_error("the header is not UTF-8"))?
            .trim()
            .to_owned();
        let done = last(&line);
        lines.push(line);
        if done {
            break;
        }
    }
    // Grows with the bytes actually read, never with a count claimed in the header.
    let mut body = Vec::new();
    r.read_to_end(&mut body)?;
    Ok((lines, body))
}

/// A numeric type of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl Scalar {
    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// The bits of the value at the start of `b`, zero-extended; `None` if `b` is too short.
    fn read(self, b: &[u8], big: bool) -> Option<u64> {
        Some(match self.size() {
            1 => u64::from(*b.first()?),
            2 => {
                let a = *b.first_chunk()?;
                u64::from(if big {
                    u16::from_be_bytes(a)
                } else {
                    u16::from_le_bytes(a)
                })
            }
            4 => {
                let a = *b.first_chunk()?;
                u64::from(if big {
                    u32::from_be_bytes(a)
                } else {
                    u32::from_le_bytes(a)
                })
            }
            _ => {
                let a = *b.first_chunk()?;
                if big {
                    u64::from_be_bytes(a)
                } else {
                    u64::from_le_bytes(a)
                }
            }
        })
    }

    /// The bits of the value written as `token`; `None` if it is not one or out of range.
    ///
    /// Integer types also take integral floats such as `1.0` or `-0`, which some exporters
    /// write, as PCL reads them.
    fn parse(self, token: &[u8]) -> Option<u64> {
        let s = std::str::from_utf8(token).ok()?;
        match self {
            Self::I8 => int::<i8>(s).map(|v| u64::from(v.cast_unsigned())),
            Self::U8 => int::<u8>(s).map(u64::from),
            Self::I16 => int::<i16>(s).map(|v| u64::from(v.cast_unsigned())),
            Self::U16 => int::<u16>(s).map(u64::from),
            Self::I32 => int::<i32>(s).map(|v| u64::from(v.cast_unsigned())),
            Self::U32 => int::<u32>(s).map(u64::from),
            Self::I64 => int::<i64>(s).map(i64::cast_unsigned),
            Self::U64 => int::<u64>(s),
            Self::F32 => s.parse::<f32>().ok().map(|v| u64::from(v.to_bits())),
            Self::F64 => s.parse::<f64>().ok().map(f64::to_bits),
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "raw holds a value of this type, and f32 storage is the documented conversion"
    )]
    fn to_f32(self, raw: u64) -> f32 {
        match self {
            Self::F32 => f32::from_bits(raw as u32),
            Self::F64 => f64::from_bits(raw) as f32,
            Self::U64 => raw as f32,
            _ => self.to_i64(raw) as f32,
        }
    }

    /// The integer value, sign-extended for signed types.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "raw holds a value of this type's width"
    )]
    fn to_i64(self, raw: u64) -> i64 {
        match self {
            Self::I8 => i64::from((raw as u8).cast_signed()),
            Self::I16 => i64::from((raw as u16).cast_signed()),
            Self::I32 => i64::from((raw as u32).cast_signed()),
            _ => raw.cast_signed(),
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "only integer types up to 32 bits map to i32; uint keeps its bits"
    )]
    fn to_i32(self, raw: u64) -> i32 {
        self.to_i64(raw) as i32
    }

    /// A non-negative integer value as a count.
    fn to_count(self, raw: u64) -> Option<usize> {
        if self.is_float() {
            return None;
        }
        usize::try_from(self.to_i64(raw)).ok()
    }
}

/// The integer written as `s`, also as an integral float token; `None` if out of range.
///
/// Plain integers take the fast standard parse, as large ASCII files are mostly those.
fn int<T: std::str::FromStr + TryFrom<i128>>(s: &str) -> Option<T> {
    s.parse().ok().or_else(|| T::try_from(integral(s)?).ok())
}

/// The value of a decimal token that is a whole number, such as `1.0`, `-0` or `1e3`.
///
/// Read digit by digit, not through f64, so a token such as `1.00000000000000001` that only
/// rounds to a whole number stays an error. Only below 2^53: an exporter writing floats cannot
/// hold larger integers exactly, so such a token may already name a rounded value.
fn integral(s: &str) -> Option<i128> {
    let (mantissa, exp) = match s.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().ok()?),
        None => (s, 0),
    };
    let (negative, digits) = match mantissa.strip_prefix('-') {
        Some(m) => (true, m),
        None => (false, mantissa.strip_prefix('+').unwrap_or(mantissa)),
    };
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    if int.is_empty() && frac.is_empty()
        || !int.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let frac = frac.trim_end_matches('0');
    let kept = if frac.is_empty() {
        int.trim_end_matches('0')
    } else {
        int
    };
    let shift = i32::try_from(int.len() - kept.len()).ok()? - i32::try_from(frac.len()).ok()?;
    let mut v = 0_i128;
    for b in kept.bytes().chain(frac.bytes()) {
        v = v.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
    }
    if v != 0 {
        v = v.checked_mul(10_i128.checked_pow(u32::try_from(exp.checked_add(shift)?).ok()?)?)?;
    }
    (v < 1 << 53).then_some(if negative { -v } else { v })
}

/// A column of a file: `count` values of type `ty` per point.
#[derive(Debug, Clone)]
struct Field {
    name: String,
    ty: Scalar,
    count: usize,
}

/// What a format maps a field to, besides user attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Builtin {
    Position(usize),
    Normal(usize),
    Color(usize),
    PackedRgb,
    Label,
}

/// Where one value of a point goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dest {
    Skip,
    Position(usize),
    Normal(usize),
    Color(usize),
    PackedRgb,
    Label,
    User { col: usize, comp: usize },
}

/// One value of a point: its type and where it goes.
#[derive(Debug, Clone, Copy)]
struct Slot {
    ty: Scalar,
    dest: Dest,
}

#[derive(Debug)]
struct UserColumn {
    name: String,
    width: usize,
    f32s: Vec<f32>,
    i32s: Vec<i32>,
    int: bool,
}

/// The decoded values, allocated for a point count already checked against the data.
#[derive(Debug, Default)]
struct Columns {
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
    labels: Vec<i32>,
    user: Vec<UserColumn>,
}

/// Maps `fields` to slots, one per value, in file order.
fn plan(
    fields: &[Field],
    builtin: impl Fn(&Field) -> Option<Builtin>,
) -> Result<(Vec<Slot>, Vec<UserColumn>)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut found = Vec::new();
    let mut slots = Vec::new();
    let mut user = Vec::new();
    for f in fields {
        if f.name == "_" {
            slots.extend((0..f.count).map(|_| Slot {
                ty: f.ty,
                dest: Dest::Skip,
            }));
            continue;
        }
        if !seen.insert(f.name.as_str()) {
            return Err(format_error(format!("field {:?} appears twice", f.name)));
        }
        if let Some(b) = builtin(f) {
            if f.count != 1 {
                return Err(format_error(format!(
                    "field {:?} must have one value",
                    f.name
                )));
            }
            found.push(b);
            let dest = match b {
                Builtin::Position(k) => Dest::Position(k),
                Builtin::Normal(k) => Dest::Normal(k),
                Builtin::Color(k) => Dest::Color(k),
                Builtin::PackedRgb => Dest::PackedRgb,
                Builtin::Label => Dest::Label,
            };
            slots.push(Slot { ty: f.ty, dest });
        } else {
            let col = user.len();
            slots.extend((0..f.count).map(|comp| Slot {
                ty: f.ty,
                dest: Dest::User { col, comp },
            }));
            user.push(UserColumn {
                name: f.name.clone(),
                width: f.count,
                f32s: Vec::new(),
                i32s: Vec::new(),
                int: !f.ty.is_float() && f.ty.size() <= 4,
            });
        }
    }
    let count = |want: fn(usize) -> Builtin| (0..3).filter(|&k| found.contains(&want(k))).count();
    if count(Builtin::Position) != 3 {
        return Err(format_error("the points need x, y and z"));
    }
    if !matches!(count(Builtin::Normal), 0 | 3) {
        return Err(format_error("normals need all three components"));
    }
    let colors = count(Builtin::Color);
    if !matches!(colors, 0 | 3) || (colors == 3 && found.contains(&Builtin::PackedRgb)) {
        return Err(format_error(
            "colors need red, green and blue, or one packed rgb field",
        ));
    }
    Ok((slots, user))
}

impl Columns {
    fn new(n: usize, slots: &[Slot], mut user: Vec<UserColumn>) -> Self {
        let has = |f: fn(Dest) -> bool| slots.iter().any(|s| f(s.dest));
        let triple = |on: bool| if on { vec![0.0; 3 * n] } else { Vec::new() };
        for u in &mut user {
            if u.int {
                u.i32s = vec![0; n * u.width];
            } else {
                u.f32s = vec![0.0; n * u.width];
            }
        }
        Self {
            positions: vec![0.0; 3 * n],
            normals: triple(has(|d| matches!(d, Dest::Normal(_)))),
            colors: triple(has(|d| matches!(d, Dest::Color(_) | Dest::PackedRgb))),
            labels: if has(|d| d == Dest::Label) {
                vec![0; n]
            } else {
                Vec::new()
            },
            user,
        }
    }

    fn set(&mut self, i: usize, slot: Slot, raw: u64) {
        let ty = slot.ty;
        match slot.dest {
            Dest::Skip => {}
            Dest::Position(k) => self.positions[3 * i + k] = ty.to_f32(raw),
            Dest::Normal(k) => self.normals[3 * i + k] = ty.to_f32(raw),
            Dest::Color(k) => {
                let max = match ty {
                    Scalar::F32 | Scalar::F64 => 1.0,
                    Scalar::U16 => 65535.0,
                    _ => 255.0,
                };
                self.colors[3 * i + k] = ty.to_f32(raw) / max;
            }
            Dest::PackedRgb => {
                let [.., r, g, b] = raw.to_be_bytes();
                for (k, c) in [r, g, b].into_iter().enumerate() {
                    self.colors[3 * i + k] = f32::from(c) / 255.0;
                }
            }
            Dest::Label => self.labels[i] = ty.to_i32(raw),
            Dest::User { col, comp } => {
                let u = &mut self.user[col];
                let at = u.width * i + comp;
                if u.int {
                    u.i32s[at] = ty.to_i32(raw);
                } else {
                    u.f32s[at] = ty.to_f32(raw);
                }
            }
        }
    }

    fn into_cloud(self) -> Result<PointCloud> {
        let n = self.positions.len() / 3;
        let mut pc = PointCloud::new(self.positions)?;
        let f32s = |v: Vec<f32>, shape| Buffer::new(v, shape).map(Attribute::F32);
        if !self.normals.is_empty() {
            pc.set_attribute(PointCloud::NORMALS, f32s(self.normals, vec![n, 3])?)?;
        }
        if !self.colors.is_empty() {
            pc.set_attribute(PointCloud::COLORS, f32s(self.colors, vec![n, 3])?)?;
        }
        if !self.labels.is_empty() {
            let labels = Attribute::I32(Buffer::new(self.labels, vec![n])?);
            pc.set_attribute(PointCloud::LABELS, labels)?;
        }
        for u in self.user {
            let shape = match u.width {
                1 => vec![n],
                9 if u.name == PointCloud::COVARIANCES => vec![n, 3, 3],
                w => vec![n, w],
            };
            if pc.attribute(&u.name).is_some() {
                return Err(format_error(format!(
                    "attribute {:?} appears twice",
                    u.name
                )));
            }
            let value = if u.int {
                Attribute::I32(Buffer::new(u.i32s, shape)?)
            } else {
                f32s(u.f32s, shape)?
            };
            pc.set_attribute(u.name, value)?;
        }
        Ok(pc)
    }
}

/// Reads binary values from a byte slice.
#[derive(Debug)]
struct Bytes<'a> {
    data: &'a [u8],
    pos: usize,
    big: bool,
}

impl Bytes<'_> {
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn value(&mut self, ty: Scalar) -> Result<u64> {
        let raw = self
            .data
            .get(self.pos..)
            .and_then(|b| ty.read(b, self.big))
            .ok_or_else(|| format_error("the data ends early"))?;
        self.pos += ty.size();
        Ok(raw)
    }

    fn skip(&mut self, len: usize) -> Result<()> {
        if len > self.remaining() {
            return Err(format_error("the data ends early"));
        }
        self.pos += len;
        Ok(())
    }
}

/// The whitespace-separated tokens of an ascii row.
fn tokens(row: &[u8]) -> impl Iterator<Item = &[u8]> {
    row.split(u8::is_ascii_whitespace).filter(|t| !t.is_empty())
}

/// The rows of an ascii body, one per non-blank line.
fn rows(body: &[u8]) -> impl Iterator<Item = &[u8]> {
    body.split(|&b| b == b'\n')
        .filter(|l| !l.trim_ascii().is_empty())
}

fn next_row<'a>(rows: &mut impl Iterator<Item = &'a [u8]>) -> Result<&'a [u8]> {
    rows.next()
        .ok_or_else(|| format_error("the data ends early"))
}

fn end_row<'a>(tokens: &mut impl Iterator<Item = &'a [u8]>) -> Result<()> {
    match tokens.next() {
        Some(_) => Err(format_error("a row holds more values than the header says")),
        None => Ok(()),
    }
}

fn parse_token<'a>(tokens: &mut impl Iterator<Item = &'a [u8]>, ty: Scalar) -> Result<u64> {
    let t = tokens
        .next()
        .ok_or_else(|| format_error("a row holds fewer values than the header says"))?;
    ty.parse(t).ok_or_else(|| {
        format_error(format!(
            "{:?} is not a valid {ty:?} value",
            String::from_utf8_lossy(t)
        ))
    })
}

/// Checks that `n` points of at least `min_bytes` each fit in `available` bytes.
fn check_fits(n: usize, min_bytes: usize, available: usize) -> Result<()> {
    if n.checked_mul(min_bytes).is_none_or(|need| need > available) {
        return Err(format_error(format!(
            "the header claims {n} points, more than the {available} bytes of data hold"
        )));
    }
    Ok(())
}

/// A writable column: `count` values per point taken from `data` at `stride * i + offset`.
#[derive(Debug, Clone, Copy)]
struct Column<'a> {
    name: &'a str,
    values: Values<'a>,
    stride: usize,
    offset: usize,
    count: usize,
}

#[derive(Debug, Clone, Copy)]
enum Values<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
    /// i32 values written with their bits as u32.
    U32(&'a [i32]),
    /// f32 colors in [0, 1] written as u8.
    Color(&'a [f32]),
    /// f32 colors packed into the bits of one f32, PCL's `rgb`.
    PackedRgb(&'a [f32]),
}

fn color_u8(c: f32) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to [0, 255] first; NaN becomes 0"
    )]
    let v = (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    v
}

impl Column<'_> {
    fn packed_rgb(&self, i: usize) -> f32 {
        let Values::PackedRgb(c) = self.values else {
            return 0.0;
        };
        let at = 3 * i;
        f32::from_bits(u32::from_be_bytes([
            0,
            color_u8(c[at]),
            color_u8(c[at + 1]),
            color_u8(c[at + 2]),
        ]))
    }

    fn put_binary(&self, i: usize, out: &mut Vec<u8>) {
        let at = self.stride * i + self.offset;
        match self.values {
            Values::F32(v) => {
                for x in &v[at..at + self.count] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Values::I32(v) | Values::U32(v) => {
                for x in &v[at..at + self.count] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Values::Color(v) => out.push(color_u8(v[at])),
            Values::PackedRgb(_) => out.extend_from_slice(&self.packed_rgb(i).to_le_bytes()),
        }
    }

    fn put_ascii(&self, i: usize, out: &mut String) {
        use std::fmt::Write as _;
        let at = self.stride * i + self.offset;
        // Writing to a String cannot fail.
        let _ = match self.values {
            Values::F32(v) => v[at..at + self.count]
                .iter()
                .try_for_each(|x| write!(out, "{x} ")),
            Values::I32(v) => v[at..at + self.count]
                .iter()
                .try_for_each(|x| write!(out, "{x} ")),
            Values::U32(v) => v[at..at + self.count]
                .iter()
                .try_for_each(|x| write!(out, "{} ", x.cast_unsigned())),
            Values::Color(v) => write!(out, "{} ", color_u8(v[at])),
            // The exponent form keeps the subnormal floats of packed colors short.
            Values::PackedRgb(_) => write!(out, "{:e} ", self.packed_rgb(i)),
        };
    }
}

/// The columns of `cloud` with the given file names for the built-in attributes, after
/// checking that it is one cloud and that every name is safe and unique in a header.
fn columns<'a>(
    cloud: &'a PointCloud,
    normals: [&'a str; 3],
    colors: &'a [&'a str],
    label: &'a str,
    reserved: &[&str],
) -> Result<Vec<Column<'a>>> {
    if cloud.batch_size() != 1 {
        return Err(format_error(
            "a file holds one cloud; write each cloud of the batch separately",
        ));
    }
    let col = |name, values, stride, offset, count| Column {
        name,
        values,
        stride,
        offset,
        count,
    };
    let pos = cloud.positions().as_slice()?;
    let mut cols: Vec<_> = ["x", "y", "z"]
        .into_iter()
        .enumerate()
        .map(|(k, name)| col(name, Values::F32(pos), 3, k, 1))
        .collect();
    let mut attrs: Vec<_> = cloud.attributes().collect();
    let builtins = [PointCloud::NORMALS, PointCloud::COLORS, PointCloud::LABELS];
    attrs.sort_by_key(|(name, _)| {
        builtins
            .iter()
            .position(|b| b == name)
            .unwrap_or(builtins.len())
    });
    for (name, attr) in attrs {
        match (name, attr) {
            (PointCloud::NORMALS, Attribute::F32(b)) => {
                let v = b.as_slice()?;
                cols.extend((0..3).map(|k| col(normals[k], Values::F32(v), 3, k, 1)));
            }
            (PointCloud::COLORS, Attribute::F32(b)) => {
                let v = b.as_slice()?;
                if let [packed] = colors {
                    cols.push(col(packed, Values::PackedRgb(v), 3, 0, 1));
                } else {
                    cols.extend(
                        colors
                            .iter()
                            .enumerate()
                            .map(|(k, n)| col(n, Values::Color(v), 3, k, 1)),
                    );
                }
            }
            (PointCloud::LABELS, Attribute::I32(b)) => {
                cols.push(col(label, Values::I32(b.as_slice()?), 1, 0, 1));
            }
            _ => {
                let valid = !name.is_empty() && name.bytes().all(|c| c.is_ascii_graphic());
                // An i32 attribute called like the label field would read back as labels, and
                // any attribute of that name would repeat the field when there are labels.
                let misread = name == label
                    && (matches!(attr, Attribute::I32(_))
                        || cloud.attribute(PointCloud::LABELS).is_some());
                if !valid || misread || reserved.contains(&name) {
                    return Err(format_error(format!(
                        "attribute {name:?} cannot be a field name in this format"
                    )));
                }
                let width: usize = attr.shape()[1..].iter().product();
                if width == 0 {
                    return Err(format_error(format!("attribute {name:?} has no values")));
                }
                let values = match attr {
                    Attribute::F32(b) => Values::F32(b.as_slice()?),
                    Attribute::I32(b) => Values::I32(b.as_slice()?),
                };
                cols.push(col(name, values, width, 0, width));
            }
        }
    }
    Ok(cols)
}

/// The body of `cols` for `n` points.
fn write_body(w: &mut impl Write, cols: &[Column<'_>], n: usize, encoding: Encoding) -> Result<()> {
    const CHUNK_POINTS: usize = 1 << 14;
    for start in (0..n).step_by(CHUNK_POINTS) {
        let points = start..n.min(start + CHUNK_POINTS);
        match encoding {
            Encoding::Binary => {
                let mut out = Vec::new();
                for i in points {
                    for c in cols {
                        c.put_binary(i, &mut out);
                    }
                }
                w.write_all(&out)?;
            }
            Encoding::Ascii => {
                let mut out = String::new();
                for i in points {
                    for c in cols {
                        c.put_ascii(i, &mut out);
                    }
                    out.pop();
                    out.push('\n');
                }
                w.write_all(out.as_bytes())?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A cloud with every attribute kind raum reads: normals, colors on the 8-bit grid,
    /// labels, and an f32 and an i32 user attribute.
    pub(crate) fn sample(n: usize) -> PointCloud {
        let f = |i: usize, k: usize| {
            #[expect(clippy::cast_precision_loss, reason = "small test indices")]
            let v = (i * 3 + k) as f32;
            v
        };
        let pos = (0..n)
            .flat_map(|i| (0..3).map(move |k| f(i, k) * 0.25 - 1.0))
            .collect();
        let mut pc = PointCloud::new(pos).unwrap();
        let attr = |v: Vec<f32>, shape| Attribute::F32(Buffer::new(v, shape).unwrap());
        let normals = (0..n)
            .flat_map(|i| (0..3).map(move |k| f(i, k).sin()))
            .collect();
        let colors = (0..n)
            .flat_map(|i| {
                (0..3).map(move |k| f32::from(u8::try_from((i * 3 + k) % 256).unwrap()) / 255.0)
            })
            .collect();
        let labels = (0..n).map(|i| i32::try_from(i).unwrap() - 1).collect();
        let ids = (0..n).map(|i| i32::try_from(i).unwrap() * 7).collect();
        let intensity = (0..n).map(|i| f(i, 0) * 0.5).collect();
        pc.set_attribute(PointCloud::NORMALS, attr(normals, vec![n, 3]))
            .unwrap();
        pc.set_attribute(PointCloud::COLORS, attr(colors, vec![n, 3]))
            .unwrap();
        pc.set_attribute(
            PointCloud::LABELS,
            Attribute::I32(Buffer::new(labels, vec![n]).unwrap()),
        )
        .unwrap();
        pc.set_attribute("intensity", attr(intensity, vec![n]))
            .unwrap();
        pc.set_attribute("ids", Attribute::I32(Buffer::new(ids, vec![n]).unwrap()))
            .unwrap();
        pc
    }

    /// Flips random bytes, truncates and appends to `valid` many times; reading must return
    /// without panicking.
    pub(crate) fn fuzz<T>(valid: &[u8], read: fn(&[u8]) -> Result<T>) {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % (1 << 31)).unwrap()
        };
        assert!(read(valid).is_ok());
        for _ in 0..20_000 {
            let mut data = valid.to_vec();
            for _ in 0..=next() % 4 {
                let at = next() % data.len();
                data[at] = match next() % 4 {
                    0 => u8::try_from(next() % 256).unwrap(),
                    1 => data[at] ^ (1 << (next() % 8)),
                    2 => b"0123456789 \n-.e"[next() % 15],
                    _ => 0xFF,
                };
            }
            match next() % 4 {
                0 => data.truncate(next() % data.len()),
                1 => data.extend_from_slice(&[0, 1, 2]),
                _ => {}
            }
            let _ = read(&data);
        }
    }

    #[test]
    fn dispatches_on_extension_and_reports_io_errors() {
        let dir = std::env::temp_dir().join(format!("raum-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pc = sample(5);
        for name in ["a.ply", "b.PCD"] {
            let path = dir.join(name);
            write(&path, &pc).unwrap();
            assert_eq!(read(&path).unwrap(), pc);
            write_ascii(&path, &pc).unwrap();
            assert_eq!(read(&path).unwrap(), pc);
        }
        assert!(matches!(read(dir.join("c.xyz")), Err(Error::Format(_))));
        assert!(matches!(
            write(dir.join("noext"), &pc),
            Err(Error::Format(_))
        ));
        let missing = read(dir.join("missing.ply")).unwrap_err();
        assert!(
            matches!(missing, Error::Io(std::io::ErrorKind::NotFound, _)),
            "{missing}"
        );
        assert!(missing.to_string().starts_with("io error: "));
        assert!(
            Error::Format("x".into())
                .to_string()
                .contains("invalid file: x")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn meshes_dispatch_on_extension() {
        let dir = std::env::temp_dir().join(format!("raum-mesh-io-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut m = crate::mesh::tests::cube(1.0);
        m.compute_vertex_normals();
        for name in ["a.ply", "b.OBJ", "c.Stl"] {
            let path = dir.join(name);
            for ascii in [false, true] {
                if ascii {
                    write_mesh_ascii(&path, &m).unwrap();
                } else {
                    write_mesh(&path, &m).unwrap();
                }
                let back = read_mesh(&path).unwrap();
                if name == "c.Stl" {
                    let joined = back.remove_duplicated_vertices();
                    assert_eq!(joined.vertices().len(), 8);
                    assert_eq!(joined.volume().unwrap(), [1.0]);
                } else {
                    assert_eq!(back, m, "{name}");
                }
            }
        }
        assert!(matches!(
            read_mesh(dir.join("d.pcd")),
            Err(Error::Format(_))
        ));
        assert!(matches!(
            write_mesh(dir.join("e"), &m),
            Err(Error::Format(_))
        ));
        assert!(matches!(read(dir.join("b.OBJ")), Err(Error::Format(_))));
        assert!(matches!(
            read_mesh(dir.join("missing.obj")),
            Err(Error::Io(std::io::ErrorKind::NotFound, _))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Files written by `Open3D` 0.20 read with the values it wrote.
    #[test]
    fn reads_every_open3d_variant() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        let positions = [1.5, -2.0, 0.25, 0.0, 1e-3, 7.0, -3.0, 4.5, 1.0];
        let normals = [0.0, 0.0, 1.0, 0.6, 0.8, 0.0, 1.0, 0.0, 0.0];
        let colors = [255_u8, 0, 128, 1, 2, 3, 0, 255, 51].map(|c| f32::from(c) / 255.0);
        for name in [
            "open3d_ascii.ply",
            "open3d_binary.ply",
            "open3d_ascii.pcd",
            "open3d_binary.pcd",
            "open3d_compressed.pcd",
        ] {
            let pc = read(dir.join(name)).unwrap();
            let attr =
                |v: &[f32]| Some(Attribute::F32(Buffer::new(v.to_vec(), vec![3, 3]).unwrap()));
            assert_eq!(pc.positions().as_slice().unwrap(), positions, "{name}");
            assert_eq!(
                pc.attribute(PointCloud::NORMALS).cloned(),
                attr(&normals),
                "{name}"
            );
            assert_eq!(
                pc.attribute(PointCloud::COLORS).cloned(),
                attr(&colors),
                "{name}"
            );
            assert_eq!(pc.attributes().count(), 2, "{name}");
        }
    }

    #[test]
    fn failed_write_keeps_the_existing_file() {
        let path = std::env::temp_dir().join(format!("raum-keep-{}.ply", std::process::id()));
        write(&path, &sample(2)).unwrap();
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        assert!(matches!(write(&path, &batch), Err(Error::Format(_))));
        assert_eq!(read(&path).unwrap(), sample(2));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn writes_through_a_temporary_file() {
        let dir = std::env::temp_dir().join(format!("raum-tmp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.pcd");
        write(&path, &sample(2)).unwrap();
        let batch = PointCloud::batched(vec![0.0; 6], vec![0, 1, 2]).unwrap();
        assert!(write(&path, &batch).is_err());
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["a.pcd"], "no temporary file is left behind");
        #[cfg(unix)]
        {
            let link = dir.join("link.pcd");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            write(&link, &sample(3)).unwrap();
            assert!(link.symlink_metadata().unwrap().is_symlink());
            assert_eq!(read(&path).unwrap(), sample(3));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn scalars_convert() {
        assert_eq!(Scalar::I8.parse(b"-1"), Some(0xFF));
        assert_eq!(Scalar::U8.parse(b"256"), None);
        assert_eq!(Scalar::F32.parse(b"x"), None);
        assert_eq!(Scalar::I16.to_f32(0xFFFE), -2.0);
        assert_eq!(Scalar::U32.to_i32(0xFFFF_FFFF), -1);
        assert_eq!(Scalar::I64.to_count(u64::MAX), None);
        assert_eq!(Scalar::F32.to_count(0), None);
        assert_eq!(Scalar::U16.read(&[1, 2], true), Some(0x0102));
        assert_eq!(Scalar::U16.read(&[1, 2], false), Some(0x0201));
        assert_eq!(Scalar::F64.read(&[0; 7], false), None);
        assert!(
            Scalar::F32
                .to_f32(Scalar::F32.parse(b"nan").unwrap())
                .is_nan()
        );
    }

    #[test]
    fn integer_fields_take_integral_floats() {
        assert_eq!(Scalar::U8.parse(b"1.0"), Some(1));
        assert_eq!(Scalar::U8.parse(b"255.000"), Some(255));
        assert_eq!(Scalar::U16.parse(b"-0"), Some(0));
        assert_eq!(Scalar::U32.parse(b"-0.0"), Some(0));
        assert_eq!(Scalar::I8.parse(b"-128.0"), Some(0x80));
        assert_eq!(Scalar::I32.parse(b"1e3"), Some(1000));
        assert_eq!(
            Scalar::I64.parse(b"9007199254740991.0"),
            Some((1 << 53) - 1)
        );
        for (ty, token) in [
            (Scalar::I32, "1.5"),
            (Scalar::U8, "256.0"),
            (Scalar::U8, "-1.0"),
            (Scalar::I8, "128.0"),
            (Scalar::U8, "-1"),
            (Scalar::I32, "nan"),
            (Scalar::I32, "inf"),
            (Scalar::I32, "1e-1"),
            // Beyond 2^53 a float token may name a different integer than the one it rounds to.
            (Scalar::I64, "9007199254740993.0"),
            (Scalar::U64, "18446744073709551615.0"),
        ] {
            assert_eq!(ty.parse(token.as_bytes()), None, "{ty:?} {token}");
        }
        assert_eq!(Scalar::U64.parse(b"18446744073709551615"), Some(u64::MAX));
        assert_eq!(Scalar::I64.parse(b"-9223372036854775808"), Some(1 << 63));
    }

    #[test]
    fn integer_fields_reject_tokens_that_only_round_to_whole_numbers() {
        for (ty, token) in [
            (Scalar::I32, "1.00000000000000001"),
            (Scalar::I32, "0.99999999999999999"),
            (Scalar::I64, "4503599627370496.4"),
            (Scalar::I32, "1.5e-20"),
        ] {
            assert_eq!(ty.parse(token.as_bytes()), None, "{ty:?} {token}");
        }
        assert_eq!(Scalar::I32.parse(b"1E+03"), Some(1000));
        assert_eq!(Scalar::I32.parse(b"+12.50e1"), Some(125));
        assert_eq!(Scalar::I32.parse(b"1200e-2"), Some(12));
        assert_eq!(Scalar::U8.parse(b"0e-5"), Some(0));
        assert_eq!(Scalar::U8.parse(b"7."), Some(7));
        for token in ["1e", ".", "-", "e3", "1.0.0", "0x10", "1_0"] {
            assert_eq!(Scalar::I32.parse(token.as_bytes()), None, "{token}");
        }
    }

    #[test]
    fn colors_quantize_and_clamp() {
        assert_eq!(color_u8(f32::NAN), 0);
        assert_eq!(color_u8(-1.0), 0);
        assert_eq!(color_u8(2.0), 255);
        assert_eq!(color_u8(0.5), 128);
    }

    #[test]
    fn check_fits_rejects_overflow_and_short_data() {
        assert!(check_fits(10, 12, 120).is_ok());
        assert!(check_fits(10, 12, 119).is_err());
        assert!(check_fits(usize::MAX, 2, usize::MAX).is_err());
    }

    #[test]
    fn header_is_bounded() {
        let endless = std::io::repeat(b'a');
        assert!(matches!(
            split_header(endless, |_| false),
            Err(Error::Format(_))
        ));
        assert!(split_header(&b"a\nb"[..], |_| false).is_err());
        assert!(split_header(&[0xFF, b'\n'][..], |_| true).is_err());
        let (lines, body) = split_header(&b"a\r\nend\nrest"[..], |l| l == "end").unwrap();
        assert_eq!(lines, ["a", "end"]);
        assert_eq!(body, b"rest");
    }
}
