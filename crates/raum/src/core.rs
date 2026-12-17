//! Point cloud buffers, attributes, batches, devices and rigid transforms.

use std::collections::BTreeMap;
use std::fmt;

use nalgebra::{
    Isometry3, Matrix3, Matrix4, Rotation3, Scalar, Translation3, UnitQuaternion, Vector3,
};

/// The error type of raum.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A buffer or attribute has the wrong shape or length.
    Shape(String),
    /// An attribute has the wrong element type.
    Dtype(String),
    /// Batch offsets do not partition the points.
    Offsets(String),
    /// A matrix is not a rigid transform.
    Transform(String),
    /// Reading or writing a file failed.
    Io(std::io::ErrorKind, String),
    /// A file is malformed or uses a feature raum does not support.
    Format(String),
    /// A parameter or value is outside its valid range.
    Value(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, msg) = match self {
            Self::Shape(m) => ("shape", m),
            Self::Dtype(m) => ("dtype", m),
            Self::Offsets(m) => ("offsets", m),
            Self::Transform(m) => ("transform", m),
            Self::Format(m) => ("file", m),
            Self::Io(_, m) => return write!(f, "io error: {m}"),
            Self::Value(m) => ("value", m),
        };
        write!(f, "invalid {kind}: {msg}")
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.kind(), e.to_string())
    }
}

/// Result with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Where the memory of a [`Buffer`] lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum Device {
    /// Host memory.
    #[default]
    Cpu,
}

/// Contiguous row-major data with a shape whose first dimension is the number of points.
#[derive(Debug, Clone, PartialEq)]
pub struct Buffer<T> {
    pub(crate) data: Vec<T>,
    pub(crate) shape: Vec<usize>,
}

impl<T> Buffer<T> {
    /// A CPU buffer of `data` laid out row-major with `shape`.
    ///
    /// # Errors
    /// [`Error::Shape`] when `shape` is empty or its product is not `data.len()`.
    pub fn new(data: Vec<T>, shape: Vec<usize>) -> Result<Self> {
        if shape.is_empty() {
            return Err(Error::Shape("a buffer needs at least one dimension".into()));
        }
        let size = shape.iter().try_fold(1_usize, |acc, &d| acc.checked_mul(d));
        if size != Some(data.len()) {
            return Err(Error::Shape(format!(
                "shape {shape:?} does not hold {} elements",
                data.len()
            )));
        }
        Ok(Self { data, shape })
    }

    /// The shape; `shape()[0]` is the number of rows.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of rows, one per point.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.shape[0]
    }

    /// Where the data lives.
    #[must_use]
    pub fn device(&self) -> Device {
        Device::Cpu
    }

    /// The data in host memory.
    ///
    /// # Errors
    /// None yet; fails for buffers on devices without host access, once such devices exist.
    pub fn as_slice(&self) -> Result<&[T]> {
        Ok(&self.data)
    }

    /// The data in host memory, mutable.
    ///
    /// # Errors
    /// As [`Buffer::as_slice`].
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        Ok(&mut self.data)
    }
}

/// The values of a named per-point attribute.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Attribute {
    /// 32-bit floats.
    F32(Buffer<f32>),
    /// 32-bit signed integers.
    I32(Buffer<i32>),
}

impl Attribute {
    /// The shape of the values.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(b) => b.shape(),
            Self::I32(b) => b.shape(),
        }
    }

    fn dtype(&self) -> &'static str {
        match self {
            Self::F32(_) => "f32",
            Self::I32(_) => "i32",
        }
    }
}

/// A point cloud or a batch of them: positions plus named attributes, one row per point.
///
/// The clouds of a batch are concatenated; cloud `b` holds the rows `offsets[b]..offsets[b + 1]`.
/// A single cloud is a batch of one.
#[derive(Debug, Clone, PartialEq)]
pub struct PointCloud {
    pub(crate) positions: Buffer<f32>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) attributes: BTreeMap<String, Attribute>,
}

impl PointCloud {
    /// Normals, f32 `[N, 3]`; rotated by [`PointCloud::transform`].
    pub const NORMALS: &str = "normals";
    /// Colors, f32 `[N, 3]`.
    pub const COLORS: &str = "colors";
    /// Covariances, f32 `[N, 3, 3]` row-major; rotated by [`PointCloud::transform`].
    pub const COVARIANCES: &str = "covariances";
    /// Labels, i32 `[N]`; signed so that `-1` can mean unlabelled or noise.
    pub const LABELS: &str = "labels";

    /// One cloud from row-major positions `[x0, y0, z0, x1, ...]` in metres.
    ///
    /// # Errors
    /// [`Error::Shape`] when the length is not a multiple of 3.
    pub fn new(positions: Vec<f32>) -> Result<Self> {
        let n = positions.len() / 3;
        Self::batched(positions, vec![0, n])
    }

    /// A batch from concatenated row-major positions and `offsets[B + 1]`.
    ///
    /// # Errors
    /// [`Error::Shape`] when the length is not a multiple of 3, [`Error::Offsets`] when the
    /// offsets do not start at 0, decrease, or do not end at the number of points.
    pub fn batched(positions: Vec<f32>, offsets: Vec<usize>) -> Result<Self> {
        if !positions.len().is_multiple_of(3) {
            return Err(Error::Shape(format!(
                "{} position values are not a multiple of 3",
                positions.len()
            )));
        }
        let n = positions.len() / 3;
        if offsets.first() != Some(&0) {
            return Err(Error::Offsets("must start at 0".into()));
        }
        if offsets.windows(2).any(|w| w[0] > w[1]) {
            return Err(Error::Offsets("must not decrease".into()));
        }
        if offsets.last() != Some(&n) {
            return Err(Error::Offsets(format!("must end at the {n} points")));
        }
        Ok(Self {
            positions: Buffer::new(positions, vec![n, 3])?,
            offsets,
            attributes: BTreeMap::new(),
        })
    }

    /// One batch of the clouds of every input, in order, with their attributes.
    ///
    /// # Errors
    /// [`Error::Value`] when the clouds do not have the same attribute names, [`Error::Dtype`]
    /// or [`Error::Shape`] when an attribute differs in element type or row shape.
    pub fn from_clouds<'a>(clouds: impl IntoIterator<Item = &'a Self>) -> Result<Self> {
        let clouds: Vec<&Self> = clouds.into_iter().collect();
        let mut positions = Vec::new();
        let mut offsets = vec![0];
        for c in &clouds {
            let base = positions.len() / 3;
            positions.extend_from_slice(c.positions.as_slice()?);
            offsets.extend(c.offsets[1..].iter().map(|o| base + o));
        }
        let mut out = Self::batched(positions, offsets)?;
        let Some(first) = clouds.first() else {
            return Ok(out);
        };
        let names = |c: &Self| c.attributes.keys().cloned().collect::<Vec<_>>();
        if let Some(c) = clouds.iter().find(|c| names(c) != names(first)) {
            return Err(Error::Value(format!(
                "clouds with attributes {:?} and {:?} cannot be batched",
                names(first),
                names(c)
            )));
        }
        for (name, attr) in &first.attributes {
            let parts = clouds.iter().map(|c| &c.attributes[name]);
            let joined = match attr {
                Attribute::F32(b) => Attribute::F32(concat(name, b, parts, |a| match a {
                    Attribute::F32(b) => Some(b),
                    Attribute::I32(_) => None,
                })?),
                Attribute::I32(b) => Attribute::I32(concat(name, b, parts, |a| match a {
                    Attribute::I32(b) => Some(b),
                    Attribute::F32(_) => None,
                })?),
            };
            out.set_attribute(name.clone(), joined)?;
        }
        Ok(out)
    }

    /// The number of points over all clouds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.rows()
    }

    /// Whether there are no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of clouds in the batch.
    #[must_use]
    pub fn batch_size(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The batch offsets `[B + 1]`.
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// The positions, f32 `[N, 3]` in metres.
    #[must_use]
    pub fn positions(&self) -> &Buffer<f32> {
        &self.positions
    }

    /// Where the data lives.
    #[must_use]
    pub fn device(&self) -> Device {
        self.positions.device()
    }

    /// The attribute called `name`.
    #[must_use]
    pub fn attribute(&self, name: &str) -> Option<&Attribute> {
        self.attributes.get(name)
    }

    /// All attributes, ordered by name.
    pub fn attributes(&self) -> impl Iterator<Item = (&str, &Attribute)> {
        self.attributes.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Sets the attribute `name`, replacing any previous one.
    ///
    /// # Errors
    /// [`Error::Shape`] when the attribute does not have one row per point, or a built-in
    /// attribute ([`PointCloud::NORMALS`] and the others) has the wrong shape;
    /// [`Error::Dtype`] when a built-in attribute has the wrong element type.
    pub fn set_attribute(&mut self, name: impl Into<String>, value: Attribute) -> Result<()> {
        let name = name.into();
        check_attribute(&name, &value, self.len(), "points")?;
        self.attributes.insert(name, value);
        Ok(())
    }

    /// Applies `tf` to the positions, normals and covariances; other attributes are kept.
    pub fn transform(&mut self, tf: &Transform) {
        let r = tf.rotation.to_rotation_matrix().into_inner();
        let t = tf.translation.vector;
        for p in self.positions.data.as_chunks_mut::<3>().0 {
            *p = (r * Vector3::from(*p) + t).into();
        }
        rotate_attributes(&mut self.attributes, &r);
    }
}

/// Checks `value` as the attribute `name` of `rows` `what` (points, faces): one row each, and
/// the element type and row shape of the built-in names such as [`PointCloud::NORMALS`].
pub(crate) fn check_attribute(
    name: &str,
    value: &Attribute,
    rows: usize,
    what: &str,
) -> Result<()> {
    let shape = value.shape();
    if shape[0] != rows {
        return Err(Error::Shape(format!(
            "attribute {name:?} has {} rows for {rows} {what}",
            shape[0]
        )));
    }
    let builtin: Option<(&str, &[usize])> = match name {
        PointCloud::NORMALS | PointCloud::COLORS => Some(("f32", &[3])),
        PointCloud::COVARIANCES => Some(("f32", &[3, 3])),
        PointCloud::LABELS => Some(("i32", &[])),
        _ => None,
    };
    if let Some((dtype, row)) = builtin {
        if value.dtype() != dtype {
            return Err(Error::Dtype(format!(
                "attribute {name:?} must be {dtype}, not {}",
                value.dtype()
            )));
        }
        if &shape[1..] != row {
            return Err(Error::Shape(format!(
                "attribute {name:?} must have rows of shape {row:?}, not {:?}",
                &shape[1..]
            )));
        }
    }
    Ok(())
}

/// Rotates the [`PointCloud::NORMALS`] and [`PointCloud::COVARIANCES`] in `attributes` by `r`.
pub(crate) fn rotate_attributes(attributes: &mut BTreeMap<String, Attribute>, r: &Matrix3<f32>) {
    if let Some(Attribute::F32(normals)) = attributes.get_mut(PointCloud::NORMALS) {
        for n in normals.data.as_chunks_mut::<3>().0 {
            *n = (r * Vector3::from(*n)).into();
        }
    }
    if let Some(Attribute::F32(covs)) = attributes.get_mut(PointCloud::COVARIANCES) {
        for c in covs.data.as_chunks_mut::<9>().0 {
            let rotated = r * Matrix3::from_row_slice(c) * r.transpose();
            // Column-major storage of the transpose is the row-major layout.
            c.copy_from_slice(rotated.transpose().as_slice());
        }
    }
}

/// The rows of the attribute `name` of every cloud, one buffer; `first` gives the row shape and
/// `pick` the buffer of each part, `None` when its element type differs.
fn concat<'a, T: Copy + 'a>(
    name: &str,
    first: &Buffer<T>,
    parts: impl Iterator<Item = &'a Attribute>,
    pick: impl Fn(&'a Attribute) -> Option<&'a Buffer<T>>,
) -> Result<Buffer<T>> {
    let row = &first.shape[1..];
    let (mut data, mut rows) = (Vec::new(), 0);
    for part in parts {
        let b = pick(part)
            .ok_or_else(|| Error::Dtype(format!("attribute {name:?} differs in element type")))?;
        if &b.shape[1..] != row {
            return Err(Error::Shape(format!(
                "attribute {name:?} has rows of shape {row:?} and {:?}",
                &b.shape[1..]
            )));
        }
        data.extend_from_slice(b.as_slice()?);
        rows += b.rows();
    }
    Buffer::new(data, [&[rows], row].concat())
}

/// A rigid transform, stored and applied in f32.
pub type Transform = Isometry3<f32>;

/// The product `t0 * t1 * ...` (the last one applies first), accumulated in f64 so that long
/// pose chains do not drift.
pub fn compose<'a>(transforms: impl IntoIterator<Item = &'a Transform>) -> Transform {
    let mut acc = Isometry3::<f64>::identity();
    for t in transforms {
        acc *= t.cast::<f64>();
    }
    acc.rotation.renormalize();
    acc.cast::<f32>()
}

/// The rigid transform of a homogeneous 4x4 matrix, checked in f64 before rounding to f32.
///
/// Each entry of `RᵀR - I` for the upper-left 3x3 block `R` may reach 7e-4; `R` is then
/// replaced by the nearest rotation.
///
/// # Errors
/// [`Error::Transform`] unless the matrix is finite, its translation fits f32, its last row
/// is `[0, 0, 0, 1]` within 1e-5 and its upper-left 3x3 block is a proper rotation within
/// 7e-4.
pub fn transform_from_matrix<T: Scalar + Into<f64>>(m: &Matrix4<T>) -> Result<Transform> {
    // Ground-truth poses from chained SLAM drift off orthonormal: the 3DMatch benchmark gt.log
    // files reach 5.1e-4 (7-scenes-redkitchen), far above their print precision. 7e-4 accepts
    // them and still rejects a 1e-3 shear or scale.
    const ROT_TOL: f64 = 7e-4;
    const ROW_TOL: f64 = 1e-5;
    let m = m.map(Into::<f64>::into);
    if m.iter().any(|v| !v.is_finite()) {
        return Err(Error::Transform("not finite".into()));
    }
    if (m.row(3) - Matrix4::identity().row(3)).amax() > ROW_TOL {
        return Err(Error::Transform("last row is not [0, 0, 0, 1]".into()));
    }
    let r = m.fixed_view::<3, 3>(0, 0).into_owned();
    if (r.transpose() * r - Matrix3::identity()).amax() > ROT_TOL || r.determinant() <= 0.0 {
        return Err(Error::Transform("not a rotation".into()));
    }
    // Nearest rotation in the Frobenius norm; det(r) > 0 makes det(UVᵀ) = +1.
    let svd = r.svd(true, true);
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(Error::Transform("not a rotation".into()));
    };
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(u * v_t));
    let translation = Translation3::from(m.fixed_view::<3, 1>(0, 3).into_owned());
    let tf = Isometry3::from_parts(translation, rotation).cast::<f32>();
    if tf.translation.vector.iter().any(|v| !v.is_finite()) {
        return Err(Error::Transform("translation overflows float32".into()));
    }
    Ok(tf)
}

impl PointCloud {
    /// A cloud of the rows `indices`, in that order, with every attribute.
    ///
    /// The batch keeps its number of segments and each row stays in its segment, so the
    /// indices must never go back to an earlier segment; increasing indices always qualify.
    /// Indices may repeat, and a single-segment cloud takes them in any order.
    ///
    /// # Errors
    /// [`Error::Value`] when an index is out of range, [`Error::Offsets`] when an index lies in
    /// an earlier segment than the one before it.
    pub fn select(&self, indices: &[u32]) -> Result<Self> {
        let mut offsets = vec![0; self.offsets.len()];
        let mut seg = 0;
        for &i in indices {
            let i = i as usize;
            if i >= self.len() {
                return Err(Error::Value(format!(
                    "index {i} is out of range for {} points",
                    self.len()
                )));
            }
            if i < self.offsets[seg] {
                return Err(Error::Offsets(format!(
                    "index {i} goes back to an earlier segment than {seg}"
                )));
            }
            while self.offsets[seg + 1] <= i {
                seg += 1;
            }
            offsets[seg + 1] += 1;
        }
        for s in 1..offsets.len() {
            offsets[s] += offsets[s - 1];
        }
        Ok(Self {
            positions: gather(&self.positions, indices),
            offsets,
            attributes: gather_attributes(&self.attributes, indices),
        })
    }
}

/// The rows `indices`, which must be in range, of every attribute.
pub(crate) fn gather_attributes(
    attributes: &BTreeMap<String, Attribute>,
    indices: &[u32],
) -> BTreeMap<String, Attribute> {
    attributes
        .iter()
        .map(|(name, attr)| {
            let attr = match attr {
                Attribute::F32(b) => Attribute::F32(gather(b, indices)),
                Attribute::I32(b) => Attribute::I32(gather(b, indices)),
            };
            (name.clone(), attr)
        })
        .collect()
}

/// The rows `indices` of `b`, which must be in range.
pub(crate) fn gather<T: Copy>(b: &Buffer<T>, indices: &[u32]) -> Buffer<T> {
    let width: usize = b.shape[1..].iter().product();
    let mut data = Vec::with_capacity(indices.len() * width);
    for &i in indices {
        let start = i as usize * width;
        data.extend_from_slice(&b.data[start..start + width]);
    }
    let mut shape = b.shape.clone();
    shape[0] = indices.len();
    Buffer { data, shape }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    fn rot_z_90() -> Transform {
        Isometry3::new(Vector3::new(1.0, 2.0, 3.0), Vector3::z() * FRAC_PI_2)
    }

    #[test]
    fn buffer_checks_shape() {
        let b = Buffer::new(vec![0_i32; 6], vec![2, 3]).unwrap();
        assert_eq!(b.shape(), &[2, 3]);
        assert_eq!(b.rows(), 2);
        assert_eq!(b.device(), Device::Cpu);
        assert_eq!(b.as_slice().unwrap().len(), 6);
        assert!(matches!(
            Buffer::new(vec![0_i32; 5], vec![2, 3]),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            Buffer::new(vec![0_i32; 1], vec![]),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            Buffer::new(vec![0_i32; 0], vec![usize::MAX, 2]),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn buffer_mut_slice_writes() {
        let mut b = Buffer::new(vec![0.0_f32; 3], vec![1, 3]).unwrap();
        b.as_mut_slice().unwrap()[1] = 2.0;
        assert!(close(b.as_slice().unwrap(), &[0.0, 2.0, 0.0]));
    }

    #[test]
    fn single_cloud_is_batch_of_one() {
        let pc = PointCloud::new(vec![0.0; 6]).unwrap();
        assert_eq!(pc.len(), 2);
        assert!(!pc.is_empty());
        assert_eq!(pc.batch_size(), 1);
        assert_eq!(pc.offsets(), &[0, 2]);
        assert_eq!(pc.positions().shape(), &[2, 3]);
        assert_eq!(pc.device(), Device::Cpu);
        assert!(PointCloud::new(vec![]).unwrap().is_empty());
    }

    #[test]
    fn positions_must_be_triples() {
        assert!(matches!(
            PointCloud::new(vec![0.0; 4]),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            PointCloud::batched(vec![0.0; 4], vec![0, 1]),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn offsets_are_validated() {
        let pts = || vec![0.0; 9];
        let pc = PointCloud::batched(pts(), vec![0, 1, 1, 3]).unwrap();
        assert_eq!(pc.batch_size(), 3);
        for bad in [vec![], vec![1, 3], vec![0, 2, 1, 3], vec![0, 2], vec![0, 4]] {
            assert!(
                matches!(
                    PointCloud::batched(pts(), bad.clone()),
                    Err(Error::Offsets(_))
                ),
                "{bad:?}"
            );
        }
        assert_eq!(
            PointCloud::batched(vec![], vec![0]).unwrap().batch_size(),
            0
        );
    }

    #[test]
    fn from_clouds_concatenates_segments_and_attributes() {
        let labelled = |pts: Vec<f32>, labels: Vec<i32>| {
            let n = labels.len();
            let mut pc = PointCloud::new(pts).unwrap();
            pc.set_attribute(
                PointCloud::LABELS,
                Attribute::I32(Buffer::new(labels, vec![n]).unwrap()),
            )
            .unwrap();
            pc
        };
        let a = labelled(vec![0.0; 6], vec![1, 2]);
        let mut b = labelled(vec![1.0; 3], vec![3]);
        b.offsets = vec![0, 0, 1];
        let pc = PointCloud::from_clouds([&a, &b]).unwrap();
        assert_eq!(pc.offsets(), &[0, 2, 2, 3]);
        assert_eq!(pc.positions().as_slice().unwrap()[6..], [1.0; 3]);
        let Some(Attribute::I32(l)) = pc.attribute(PointCloud::LABELS) else {
            panic!()
        };
        assert_eq!(l.as_slice().unwrap(), &[1, 2, 3]);
        assert_eq!(l.shape(), &[3]);

        let empty = PointCloud::from_clouds([]).unwrap();
        assert_eq!((empty.len(), empty.batch_size()), (0, 0));

        let bare = PointCloud::new(vec![0.0; 3]).unwrap();
        assert!(matches!(
            PointCloud::from_clouds([&a, &bare]),
            Err(Error::Value(_))
        ));
        // Built-in names refuse f32 labels, so set the field directly.
        let mut floats = bare.clone();
        floats.attributes.insert(
            PointCloud::LABELS.into(),
            Attribute::F32(Buffer::new(vec![0.0], vec![1]).unwrap()),
        );
        assert!(matches!(
            PointCloud::from_clouds([&a, &floats]),
            Err(Error::Dtype(_))
        ));
        let feat = |cols: usize| {
            let mut pc = bare.clone();
            pc.set_attribute(
                "feat",
                Attribute::F32(Buffer::new(vec![0.0; cols], vec![1, cols]).unwrap()),
            )
            .unwrap();
            pc
        };
        assert!(matches!(
            PointCloud::from_clouds([&feat(2), &feat(3)]),
            Err(Error::Shape(_))
        ));
        assert_eq!(
            PointCloud::from_clouds([&feat(2), &feat(2)])
                .unwrap()
                .attribute("feat")
                .unwrap()
                .shape(),
            &[2, 2]
        );
    }

    #[test]
    fn attribute_rows_must_match_points() {
        let mut pc = PointCloud::new(vec![0.0; 6]).unwrap();
        let three = Attribute::F32(Buffer::new(vec![0.0; 9], vec![3, 3]).unwrap());
        assert!(matches!(
            pc.set_attribute("user", three),
            Err(Error::Shape(_))
        ));
    }

    #[test]
    fn builtin_attributes_check_dtype_and_shape() {
        let mut pc = PointCloud::new(vec![0.0; 6]).unwrap();
        let f32s = |shape: Vec<usize>| {
            let len = shape.iter().product();
            Attribute::F32(Buffer::new(vec![0.0; len], shape).unwrap())
        };
        let labels = Attribute::I32(Buffer::new(vec![-1, 4], vec![2]).unwrap());
        pc.set_attribute(PointCloud::NORMALS, f32s(vec![2, 3]))
            .unwrap();
        pc.set_attribute(PointCloud::COLORS, f32s(vec![2, 3]))
            .unwrap();
        pc.set_attribute(PointCloud::COVARIANCES, f32s(vec![2, 3, 3]))
            .unwrap();
        pc.set_attribute(PointCloud::LABELS, labels.clone())
            .unwrap();
        let err = |r: Result<()>| r.unwrap_err();
        assert!(matches!(
            err(pc.set_attribute(PointCloud::NORMALS, f32s(vec![2, 2]))),
            Error::Shape(_)
        ));
        assert!(matches!(
            err(pc.set_attribute(PointCloud::COVARIANCES, f32s(vec![2, 9]))),
            Error::Shape(_)
        ));
        assert!(matches!(
            err(pc.set_attribute(PointCloud::LABELS, f32s(vec![2]))),
            Error::Dtype(_)
        ));
        assert!(matches!(
            err(pc.set_attribute(PointCloud::COLORS, labels.clone())),
            Error::Dtype(_)
        ));
        assert_eq!(pc.attribute(PointCloud::LABELS), Some(&labels));
        assert_eq!(pc.attribute(PointCloud::LABELS).unwrap().shape(), &[2]);
    }

    #[test]
    fn user_attributes_take_any_row_shape() {
        let mut pc = PointCloud::new(vec![0.0; 6]).unwrap();
        let feat = Attribute::F32(Buffer::new(vec![0.0; 2 * 33], vec![2, 33]).unwrap());
        let ids = Attribute::I32(Buffer::new(vec![7, 8], vec![2]).unwrap());
        pc.set_attribute("fpfh", feat).unwrap();
        pc.set_attribute("ids", ids).unwrap();
        let names: Vec<_> = pc.attributes().map(|(k, _)| k).collect();
        assert_eq!(names, ["fpfh", "ids"]);
        assert!(pc.attribute("missing").is_none());
    }

    #[test]
    fn transform_moves_positions_rotates_normals_keeps_colors() {
        let mut pc = PointCloud::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        let normals = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let colors = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        pc.set_attribute(
            PointCloud::NORMALS,
            Attribute::F32(Buffer::new(normals, vec![2, 3]).unwrap()),
        )
        .unwrap();
        pc.set_attribute(
            PointCloud::COLORS,
            Attribute::F32(Buffer::new(colors.clone(), vec![2, 3]).unwrap()),
        )
        .unwrap();
        pc.transform(&rot_z_90());
        assert!(close(
            pc.positions().as_slice().unwrap(),
            &[1.0, 3.0, 3.0, 1.0, 2.0, 4.0]
        ));
        let Some(Attribute::F32(n)) = pc.attribute(PointCloud::NORMALS) else {
            panic!()
        };
        assert!(close(
            n.as_slice().unwrap(),
            &[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]
        ));
        let Some(Attribute::F32(c)) = pc.attribute(PointCloud::COLORS) else {
            panic!()
        };
        assert!(close(c.as_slice().unwrap(), &colors));
    }

    #[test]
    fn transform_rotates_covariances() {
        let mut pc = PointCloud::new(vec![0.0; 3]).unwrap();
        // Variance 4 along x and 1 along y, with an xz term to check the row-major layout.
        let cov = vec![4.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.5, 0.0, 9.0];
        pc.set_attribute(
            PointCloud::COVARIANCES,
            Attribute::F32(Buffer::new(cov, vec![1, 3, 3]).unwrap()),
        )
        .unwrap();
        pc.transform(&rot_z_90());
        let Some(Attribute::F32(c)) = pc.attribute(PointCloud::COVARIANCES) else {
            panic!()
        };
        // x -> y and y -> -x: the variances swap and the xz term moves to yz.
        assert!(close(
            c.as_slice().unwrap(),
            &[1.0, 0.0, 0.0, 0.0, 4.0, 0.5, 0.0, 0.5, 9.0]
        ));
    }

    #[test]
    fn compose_applies_last_first_in_f64() {
        let a = rot_z_90();
        let b = Isometry3::translation(1.0, 0.0, 0.0);
        let p = compose([&a, &b]) * nalgebra::Point3::origin();
        assert!(close(p.coords.as_slice(), &[1.0, 3.0, 3.0]));
        assert_eq!(compose([]), Transform::identity());

        // 10^5 small steps of a full turn end at the identity.
        let step = Isometry3::rotation(
            Vector3::new(0.3, 0.4, 0.5).normalize() * (std::f32::consts::TAU / 1e5),
        );
        let chain = compose(std::iter::repeat_n(&step, 100_000));
        assert!(chain.rotation.angle() < 1e-3, "{}", chain.rotation.angle());
        assert!((chain.rotation.norm() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn matrix_to_transform_validates() {
        let tf = rot_z_90();
        let m = tf.to_homogeneous();
        let back = transform_from_matrix(&m).unwrap();
        assert!(close(
            back.to_homogeneous().as_slice(),
            tf.to_homogeneous().as_slice()
        ));

        let mut bottom = m;
        bottom[(3, 0)] = 0.1;
        let mut scaled = m;
        scaled[(2, 2)] *= 2.0;
        let mut nan = m;
        nan[(1, 3)] = f32::NAN;
        let mirror = Matrix4::new_nonuniform_scaling(&Vector3::new(-1.0, 1.0, 1.0));
        for bad in [bottom, scaled, nan, mirror] {
            assert!(
                matches!(transform_from_matrix(&bad), Err(Error::Transform(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn matrix_check_accepts_rounded_rotations_rejects_shear_and_inversion() {
        let tf: Transform =
            Isometry3::new(Vector3::new(0.1, -2.0, 5.0), Vector3::new(0.3, -1.1, 2.0));
        assert!(transform_from_matrix(&tf.to_homogeneous()).is_ok());
        let mut shear = Matrix4::identity();
        shear[(0, 1)] = 1e-3;
        let inversion = Matrix4::new_nonuniform_scaling(&Vector3::new(-1.0, -1.0, -1.0));
        for bad in [shear, inversion] {
            assert!(
                matches!(transform_from_matrix(&bad), Err(Error::Transform(_))),
                "{bad}"
            );
        }
    }

    #[test]
    #[expect(clippy::unreadable_literal, reason = "copied verbatim from gt.log")]
    fn matrix_check_projects_drifted_ground_truth_and_rejects_non_rigid() {
        // 3DMatch 7-scenes-redkitchen gt.log, pairs (0, 1) and (0, 39).
        #[rustfmt::skip]
        let pair_0_1 = Matrix4::<f64>::new(
            9.96926560e-01, 6.68735757e-02, -4.06664421e-02, -1.15576939e-01,
            -6.61289946e-02, 9.97617877e-01, 1.94008687e-02, -3.87705398e-02,
            4.18675510e-02, -1.66517807e-02, 9.98977765e-01, 1.14874890e-01,
            0.0, 0.0, 0.0, 1.0,
        );
        #[rustfmt::skip]
        let pair_0_39 = Matrix4::<f64>::new(
            6.71710116e-01, -5.05271520e-01, 5.41341947e-01, -3.49363580e-01,
            3.29799750e-01, 8.58532310e-01, 3.92049444e-01, -6.78959205e-01,
            -6.62994661e-01, -8.48368630e-02, 7.43463065e-01, 3.78841088e-01,
            0.0, 0.0, 0.0, 1.0,
        );
        let deviation = |m: &Matrix3<f64>| (m.transpose() * m - Matrix3::identity()).amax();
        for (m, drift) in [(pair_0_1, 1.3e-5), (pair_0_39, 5.0e-4)] {
            let r = m.fixed_view::<3, 3>(0, 0).into_owned();
            assert!(deviation(&r) > drift, "{}", deviation(&r));
            let tf = transform_from_matrix(&m).unwrap().cast::<f64>();
            let out = tf.rotation.to_rotation_matrix().into_inner();
            assert!(
                deviation(&out) < 4.0 * f64::from(f32::EPSILON),
                "{}",
                deviation(&out)
            );
            assert!((out - r).amax() < drift, "{}", (out - r).amax());
            let t = m.fixed_view::<3, 1>(0, 3).into_owned();
            assert!((tf.translation.vector - t).amax() < 1e-7);
        }

        let mut reflected = pair_0_1;
        reflected.set_column(0, &-pair_0_1.column(0));
        let scaled = pair_0_1 * Matrix4::new_nonuniform_scaling(&Vector3::repeat(1.001));
        let scaled_axis =
            pair_0_1 * Matrix4::new_nonuniform_scaling(&Vector3::new(1.0, 1.0, 1.001));
        let mut bottom = pair_0_1;
        bottom[(3, 2)] = 1e-4;
        let mut far = pair_0_1;
        far[(0, 3)] = 1e40;
        for bad in [reflected, scaled, scaled_axis, bottom, far] {
            assert!(
                matches!(transform_from_matrix(&bad), Err(Error::Transform(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn covariance_layout_is_row_major() {
        let mut pc = PointCloud::new(vec![0.0; 3]).unwrap();
        // Only entry (0, 1) is set; symmetric matrices cannot tell the layouts apart.
        let cov = vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        pc.set_attribute(
            PointCloud::COVARIANCES,
            Attribute::F32(Buffer::new(cov, vec![1, 3, 3]).unwrap()),
        )
        .unwrap();
        pc.transform(&rot_z_90());
        let Some(Attribute::F32(c)) = pc.attribute(PointCloud::COVARIANCES) else {
            panic!()
        };
        // R e_x e_y^T R^T = e_y (-e_x)^T: only entry (1, 0) = -1.
        assert!(close(
            c.as_slice().unwrap(),
            &[0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        ));
    }

    #[test]
    fn error_displays_kind_and_message() {
        assert_eq!(
            Error::Offsets("must start at 0".into()).to_string(),
            "invalid offsets: must start at 0"
        );
    }

    #[test]
    fn select_gathers_rows_attributes_and_segments() {
        let positions = (0..15_u8).map(f32::from).collect();
        let mut pc = PointCloud::batched(positions, vec![0, 2, 2, 5]).unwrap();
        let labels = Attribute::I32(Buffer::new(vec![10, 11, 12, 13, 14], vec![5]).unwrap());
        let feat =
            Attribute::F32(Buffer::new((0..10_u8).map(f32::from).collect(), vec![5, 2]).unwrap());
        let empty = Attribute::F32(Buffer::new(vec![], vec![5, 0]).unwrap());
        pc.set_attribute(PointCloud::LABELS, labels).unwrap();
        pc.set_attribute("feat", feat).unwrap();
        pc.set_attribute("empty", empty).unwrap();

        let s = pc.select(&[1, 3, 3, 4]).unwrap();
        assert_eq!(s.offsets(), &[0, 1, 1, 4]);
        assert!(close(
            s.positions().as_slice().unwrap(),
            &[
                3.0, 4.0, 5.0, 9.0, 10.0, 11.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0
            ]
        ));
        let Some(Attribute::I32(l)) = s.attribute(PointCloud::LABELS) else {
            panic!()
        };
        assert_eq!(l.as_slice().unwrap(), &[11, 13, 13, 14]);
        let Some(Attribute::F32(f)) = s.attribute("feat") else {
            panic!()
        };
        assert_eq!(f.shape(), &[4, 2]);
        assert!(close(
            f.as_slice().unwrap(),
            &[2.0, 3.0, 6.0, 7.0, 6.0, 7.0, 8.0, 9.0]
        ));
        assert_eq!(s.attribute("empty").unwrap().shape(), &[4, 0]);

        let none = pc.select(&[]).unwrap();
        assert_eq!(none.offsets(), &[0, 0, 0, 0]);
        assert_eq!(none.attribute("feat").unwrap().shape(), &[0, 2]);
        assert!(matches!(pc.select(&[5]), Err(Error::Value(_))));
        assert!(matches!(pc.select(&[3, 0]), Err(Error::Offsets(_))));
        // Back within the same segment is fine.
        assert_eq!(pc.select(&[4, 2]).unwrap().offsets(), &[0, 0, 0, 2]);
    }
}
