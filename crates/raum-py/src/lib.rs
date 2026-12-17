//! Python bindings of raum, imported as `raum._raum`.
//!
//! Array arguments take numpy arrays, anything numpy converts, and CPU tensors with
//! `__dlpack__` (torch, jax); they are always copied. Results are numpy arrays that own their
//! memory; `torch.from_dlpack` shares it. The `array` module explains why.

mod array;
mod cluster;
mod features;
mod global_registration;
mod octree;
mod region;
mod registration;
mod sac;
mod supervoxel;

use std::path::PathBuf;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use raum::features::{CURVATURE, Regularization, Search};
use raum::nalgebra::Matrix4;
use raum::{Attribute, Buffer};

use crate::array::{cast, copy, copy_out, count, export, filled, ndarray, scalar};

fn py_err(e: &raum::Error) -> PyErr {
    match e {
        // pyo3 maps the kind to the matching OSError subclass, such as FileNotFoundError.
        raum::Error::Io(kind, msg) => std::io::Error::new(*kind, msg.clone()).into(),
        raum::Error::Dtype(_) => PyTypeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// A copy of the array-like `obj` as the attribute `name`: float32 for the built-in float
/// attributes and any float array, int32 for labels and any integer array.
fn read_attribute(name: &str, obj: &Bound<'_, PyAny>) -> PyResult<Attribute> {
    let arr = ndarray(obj)?;
    let float = match name {
        raum::PointCloud::NORMALS
        | raum::PointCloud::COLORS
        | raum::PointCloud::COVARIANCES
        | CURVATURE => true,
        raum::PointCloud::LABELS => false,
        _ => match arr
            .getattr("dtype")?
            .getattr("kind")?
            .extract::<String>()?
            .as_str()
        {
            "f" => true,
            "i" | "u" => false,
            _ => return Err(array::unsupported(&arr)?),
        },
    };
    if float {
        let (data, shape) = copy::<f32>(&cast::<f32>(&arr, name)?)?;
        Ok(Attribute::F32(
            Buffer::new(data, shape).map_err(|e| py_err(&e))?,
        ))
    } else {
        let (data, shape) = copy::<i32>(&cast::<i32>(&arr, name)?)?;
        Ok(Attribute::I32(
            Buffer::new(data, shape).map_err(|e| py_err(&e))?,
        ))
    }
}

/// A numpy copy of `attr`.
fn attribute_array<'py>(py: Python<'py>, attr: &Attribute) -> PyResult<Bound<'py, PyAny>> {
    match attr {
        Attribute::F32(b) => export(
            py,
            b.as_slice().map_err(|e| py_err(&e))?.to_vec(),
            b.shape(),
        ),
        Attribute::I32(b) => export(
            py,
            b.as_slice().map_err(|e| py_err(&e))?.to_vec(),
            b.shape(),
        ),
        _ => Err(PyTypeError::new_err(
            "attribute type not supported in Python",
        )),
    }
}

/// A point cloud or a batch of them: positions `[N, 3]` in metres plus named per-point
/// attributes, stored as float32 and int32.
///
/// The clouds of a batch are concatenated; cloud `b` holds the points
/// `offsets[b]:offsets[b + 1]`. Every getter returns an independent numpy copy.
#[pyclass(module = "raum")]
#[derive(Debug)]
struct PointCloud(raum::PointCloud);

impl PointCloud {
    fn get(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .attribute(name)
            .map(|a| attribute_array(py, a).map(Bound::unbind))
            .transpose()
    }

    fn set(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let attr = read_attribute(name, value)?;
        self.0.set_attribute(name, attr).map_err(|e| py_err(&e))
    }

    /// Runs `f` on the cloud without the GIL, holding it exclusively meanwhile.
    fn detach_mut(
        &mut self,
        py: Python<'_>,
        f: impl FnOnce(&mut raum::PointCloud) -> raum::Result<()> + Send,
    ) -> PyResult<()> {
        let cloud = &mut self.0;
        py.detach(|| f(cloud)).map_err(|e| py_err(&e))
    }
}

/// The neighbourhood search of the `knn` and `radius` arguments: either alone, or both for the
/// at most `knn` nearest points within `radius`.
fn search(knn: Option<&Bound<'_, PyAny>>, radius: Option<&Bound<'_, PyAny>>) -> PyResult<Search> {
    let knn = knn.map(|k| count(k, "knn")).transpose()?;
    let radius = radius.map(|r| scalar::<f32>(r, "radius")).transpose()?;
    match (knn, radius) {
        (Some(k), None) => Ok(Search::Knn(k)),
        (None, Some(r)) => Ok(Search::Radius(r)),
        (Some(k), Some(radius)) => Ok(Search::Hybrid { radius, k }),
        (None, None) => Err(PyValueError::new_err("set knn, radius or both")),
    }
}

#[pymethods]
impl PointCloud {
    /// A cloud from `[N, 3]` positions, plus optional `[N, 3]` normals and colors,
    /// `[N, 3, 3]` covariances and `[N]` integer labels.
    #[new]
    #[pyo3(signature = (positions, *, normals = None, colors = None, covariances = None, labels = None))]
    fn new(
        positions: &Bound<'_, PyAny>,
        normals: Option<&Bound<'_, PyAny>>,
        colors: Option<&Bound<'_, PyAny>>,
        covariances: Option<&Bound<'_, PyAny>>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let data = array::read::<f32>(positions, "positions", &[None, Some(3)])?;
        let mut cloud = Self(raum::PointCloud::new(data).map_err(|e| py_err(&e))?);
        for (name, value) in [
            (raum::PointCloud::NORMALS, normals),
            (raum::PointCloud::COLORS, colors),
            (raum::PointCloud::COVARIANCES, covariances),
            (raum::PointCloud::LABELS, labels),
        ] {
            if let Some(value) = value {
                cloud.set(name, value)?;
            }
        }
        Ok(cloud)
    }

    /// A batch from concatenated `[N, 3]` positions and `[B + 1]` integer offsets that start
    /// at 0, never decrease and end at `N`.
    #[staticmethod]
    fn batched(positions: &Bound<'_, PyAny>, offsets: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = array::read::<f32>(positions, "positions", &[None, Some(3)])?;
        let offsets = array::read::<i64>(offsets, "offsets", &[None])?
            .into_iter()
            .map(usize::try_from)
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("invalid offsets: must not be negative"))?;
        raum::PointCloud::batched(data, offsets)
            .map(Self)
            .map_err(|e| py_err(&e))
    }

    /// One batch of the clouds of every input, in order. All inputs must have the same
    /// attributes.
    #[staticmethod]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "pyo3 cannot extract a slice of borrowed clouds"
    )]
    fn from_clouds(py: Python<'_>, clouds: Vec<PyRef<'_, Self>>) -> PyResult<Self> {
        let clouds: Vec<&raum::PointCloud> = clouds.iter().map(|c| &c.0).collect();
        py.detach(|| raum::PointCloud::from_clouds(clouds))
            .map(Self)
            .map_err(|e| py_err(&e))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let names = PyList::new(py, self.0.attributes().map(|(k, _)| k))?;
        Ok(format!(
            "PointCloud(points={}, batch_size={}, attributes={})",
            self.0.len(),
            self.0.batch_size(),
            names.repr()?
        ))
    }

    /// The number of clouds in the batch.
    #[getter]
    fn batch_size(&self) -> usize {
        self.0.batch_size()
    }

    /// The int64 batch offsets `[B + 1]`.
    #[getter]
    fn offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let offsets = self
            .0
            .offsets()
            .iter()
            .map(|&o| i64::try_from(o))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let n = offsets.len();
        export(py, offsets, &[n])
    }

    /// A float32 `[N, 3]` copy of the positions.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let data = self.0.positions().as_slice().map_err(|e| py_err(&e))?;
        export(py, data.to_vec(), &[self.0.len(), 3])
    }

    /// A float32 `[N, 3]` copy of the normals, `None` when unset.
    #[getter]
    fn normals(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.get(py, raum::PointCloud::NORMALS)
    }

    #[setter]
    fn set_normals(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(raum::PointCloud::NORMALS, value)
    }

    /// A float32 `[N, 3]` copy of the colors, `None` when unset.
    #[getter]
    fn colors(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.get(py, raum::PointCloud::COLORS)
    }

    #[setter]
    fn set_colors(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(raum::PointCloud::COLORS, value)
    }

    /// A float32 `[N, 3, 3]` copy of the covariances, `None` when unset.
    #[getter]
    fn covariances(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.get(py, raum::PointCloud::COVARIANCES)
    }

    #[setter]
    fn set_covariances(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(raum::PointCloud::COVARIANCES, value)
    }

    /// An int32 `[N]` copy of the labels, `None` when unset.
    #[getter]
    fn labels(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.get(py, raum::PointCloud::LABELS)
    }

    #[setter]
    fn set_labels(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(raum::PointCloud::LABELS, value)
    }

    /// A copy of the attribute `name`; raises `KeyError` when it is not set.
    fn attribute(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.get(py, name)?
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }

    /// Sets the attribute `name` to a copy of `array`, one row per point. Built-in names
    /// convert to their dtype; other names store float arrays as float32 and integer arrays
    /// as int32.
    fn set_attribute(&mut self, name: &str, array: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(name, array)
    }

    /// Copies of the named attributes, such as normals, colors and labels.
    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, attr) in self.0.attributes() {
            out.set_item(name, attribute_array(py, attr)?)?;
        }
        Ok(out)
    }

    /// Applies the rigid transform given as a homogeneous 4x4 matrix, in place.
    ///
    /// Runs without the GIL and holds the cloud exclusively meanwhile: other threads that
    /// use the cloud then raise `RuntimeError` (already mutably borrowed) instead of reading
    /// half-moved points.
    fn transform(&mut self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
        let m = array::read::<f64>(matrix, "matrix", &[Some(4), Some(4)])?;
        let tf =
            raum::transform_from_matrix(&Matrix4::from_row_slice(&m)).map_err(|e| py_err(&e))?;
        let cloud = &mut self.0;
        py.detach(|| cloud.transform(&tf));
        Ok(())
    }

    /// Sets `normals` to the unit normal of each point's neighbourhood and the attribute
    /// `curvature` to its surface variation `λ0 / (λ0 + λ1 + λ2)`, in place.
    ///
    /// The neighbourhood is the `knn` nearest points, all points within `radius` metres, or
    /// with both the at most `knn` nearest within `radius`; the point itself counts. The
    /// normals are not oriented. Points with fewer than 3 neighbours, coincident neighbours
    /// or a non-finite coordinate get the normal `[0, 0, 0]` and the curvature NaN. Runs
    /// without the GIL and holds the cloud exclusively meanwhile, like `transform`.
    #[pyo3(signature = (*, knn = None, radius = None))]
    fn estimate_normals(
        &mut self,
        py: Python<'_>,
        knn: Option<&Bound<'_, PyAny>>,
        radius: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let search = search(knn, radius)?;
        self.detach_mut(py, |c| raum::features::estimate_normals(c, search))
    }

    /// Sets `covariances` to the covariance of each point's neighbourhood (chosen as in
    /// `estimate_normals`), normalised by the number of points, in place.
    ///
    /// With `plane_epsilon`, each covariance keeps its eigenvectors and gets the eigenvalues
    /// `(plane_epsilon, 1, 1)`, the plane model of generalized ICP (`small_gicp` uses 1e-3).
    /// Invalid neighbourhoods get the identity. Runs without the GIL and holds the cloud
    /// exclusively meanwhile, like `transform`.
    #[pyo3(signature = (*, knn = None, radius = None, plane_epsilon = None))]
    fn estimate_covariances(
        &mut self,
        py: Python<'_>,
        knn: Option<&Bound<'_, PyAny>>,
        radius: Option<&Bound<'_, PyAny>>,
        plane_epsilon: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let search = search(knn, radius)?;
        let reg = plane_epsilon
            .map(|e| scalar::<f32>(e, "plane_epsilon"))
            .transpose()?
            .map(|epsilon| Regularization::Plane { epsilon });
        self.detach_mut(py, |c| raum::features::estimate_covariances(c, search, reg))
    }

    /// Flips each normal to point towards `location`, a `[3]` point in metres for every cloud
    /// of the batch or `[B, 3]` with one per cloud, in place. Normals perpendicular to the
    /// view ray and `[0, 0, 0]` stay. Runs without the GIL and holds the cloud exclusively
    /// meanwhile, like `transform`.
    fn orient_normals_towards_camera_location(
        &mut self,
        py: Python<'_>,
        location: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let (data, shape) = copy::<f32>(&cast::<f32>(&ndarray(location)?, "location")?)?;
        let mut points = data.as_chunks::<3>().0.to_vec();
        match shape[..] {
            [3] => points = vec![points[0]; self.0.batch_size()],
            [_, 3] => {}
            _ => {
                return Err(PyValueError::new_err(format!(
                    "expected an array of shape (3) or (B, 3), got {shape:?}"
                )));
            }
        }
        self.detach_mut(py, |c| {
            raum::features::orient_normals_towards_points(c, &points)
        })
    }

    /// Flips each normal to have a non-negative component along the `[3]` `direction`, in
    /// place. Normals perpendicular to it and `[0, 0, 0]` stay. Runs without the GIL and holds
    /// the cloud exclusively meanwhile, like `transform`.
    fn orient_normals_to_align_with_direction(
        &mut self,
        py: Python<'_>,
        direction: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let d = array::read::<f32>(direction, "direction", &[Some(3)])?;
        let d = [d[0], d[1], d[2]];
        self.detach_mut(py, |c| {
            raum::features::orient_normals_towards_direction(c, d)
        })
    }

    /// Orients the normals consistently by propagation along the minimum spanning tree of the
    /// `k`-nearest-neighbour graph (Hoppe et al. 1992), in place.
    ///
    /// Unlike `Open3D`, the graph has only the kNN edges, so parts that no edge joins are
    /// oriented independently, each from its highest point with the normal turned to
    /// non-negative z (`Open3D` adds Delaunay edges and starts from the lowest point, turned to
    /// negative z); closed surfaces get outward normals. Normals `[0, 0, 0]` stay. Runs
    /// without the GIL and holds the cloud exclusively meanwhile, like `transform`.
    fn orient_normals_consistent_tangent_plane(
        &mut self,
        py: Python<'_>,
        k: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let k = count(k, "k")?;
        self.detach_mut(py, |c| raum::features::orient_normals_consistently(c, k))
    }
}

/// The optional `[3]` origin argument in meters, kept in f64.
fn origin(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[f64; 3]>> {
    obj.map(|o| {
        let v = array::read::<f64>(o, "origin", &[Some(3)])?;
        Ok([v[0], v[1], v[2]])
    })
    .transpose()
}

/// Reads a `.ply`, `.pcd`, `.las`, `.laz` or `.e57` point cloud, LAS and E57 positions
/// relative to `origin`.
#[pyfunction]
#[pyo3(signature = (path, *, origin = None))]
fn read(py: Python<'_>, path: PathBuf, origin: Option<&Bound<'_, PyAny>>) -> PyResult<PointCloud> {
    let origin = self::origin(origin)?;
    py.detach(|| match origin {
        Some(o) => raum::io::read_with_origin(path, o),
        None => raum::io::read(path),
    })
    .map(PointCloud)
    .map_err(|e| py_err(&e))
}

/// Writes a point cloud as `.ply`, `.pcd`, `.las` or `.laz`, binary unless `ascii` is true,
/// LAS positions plus `origin`.
#[pyfunction]
#[pyo3(signature = (path, cloud, *, ascii = false, origin = None))]
fn write(
    py: Python<'_>,
    path: PathBuf,
    cloud: &PointCloud,
    ascii: bool,
    origin: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let origin = self::origin(origin)?;
    let cloud = &cloud.0;
    py.detach(|| match (origin, ascii) {
        (Some(o), false) => raum::io::write_with_origin(path, cloud, o),
        (Some(_), true) => Err(raum::Error::Value(
            "an origin applies only to binary LAS and LAZ files".into(),
        )),
        (None, true) => raum::io::write_ascii(path, cloud),
        (None, false) => raum::io::write(path, cloud),
    })
    .map_err(|e| py_err(&e))
}

type Arrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

/// A kd-tree over the points of a cloud for exact nearest-neighbor search.
///
/// Every search returns int64 indices into the points and float32 squared distances in square
/// metres, ordered by distance, ties by index.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct KdTree(raum::spatial::KdTree);

impl KdTree {
    /// Runs `search` on the queries without the GIL. A `PointCloud` is searched segment by
    /// segment; an array is one segment.
    fn search<T: Send>(
        queries: &Bound<'_, PyAny>,
        search: impl FnOnce(&raum::PointCloud) -> PyResult<T> + Send,
    ) -> PyResult<T> {
        let py = queries.py();
        if let Ok(cloud) = queries.cast::<PointCloud>() {
            let cloud = &cloud.try_borrow()?.0;
            return py.detach(|| search(cloud));
        }
        let data = array::read::<f32>(queries, "queries", &[None, Some(3)])?;
        let cloud = raum::PointCloud::new(data).map_err(|e| py_err(&e))?;
        py.detach(|| search(&cloud))
    }

    /// Runs `search` and pads its lists to `[Q, k]` with index -1 and distance inf.
    fn padded<'py>(
        queries: &Bound<'py, PyAny>,
        k: usize,
        search: impl Fn(&raum::PointCloud) -> raum::Result<raum::spatial::NeighborLists> + Sync,
    ) -> PyResult<Arrays<'py>> {
        let (idx, d2, q) = Self::search(queries, |qs| {
            let q = qs.len();
            // Allocated before searching, so that a huge `k` raises `MemoryError` at once.
            let mut idx = filled(q.checked_mul(k), -1_i64)?;
            let mut d2 = filled(q.checked_mul(k), f32::INFINITY)?;
            let lists = search(qs).map_err(|e| py_err(&e))?;
            for i in 0..q {
                let (found, dist) = lists.get(i).unwrap_or_default();
                for (j, (&f, &d)) in found.iter().zip(dist).enumerate() {
                    idx[i * k + j] = i64::from(f);
                    d2[i * k + j] = d;
                }
            }
            Ok((idx, d2, q))
        })?;
        let py = queries.py();
        Ok((export(py, idx, &[q, k])?, export(py, d2, &[q, k])?))
    }

    /// Runs `search` and returns its lists flat: indices, squared distances and `[Q + 1]`
    /// offsets.
    fn flat<'py>(
        queries: &Bound<'py, PyAny>,
        search: impl Fn(&raum::PointCloud) -> raum::Result<raum::spatial::NeighborLists> + Sync,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (idx, d2, offsets) = Self::search(queries, |qs| {
            let lists = search(qs).map_err(|e| py_err(&e))?;
            let idx: Vec<i64> = lists.indices.iter().map(|&i| i64::from(i)).collect();
            let offsets = lists
                .offsets
                .iter()
                .map(|&o| i64::try_from(o))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((idx, lists.dist2, offsets))
        })?;
        let py = queries.py();
        let (n, q1) = (idx.len(), offsets.len());
        Ok((
            export(py, idx, &[n])?,
            export(py, d2, &[n])?,
            export(py, offsets, &[q1])?,
        ))
    }
}

#[pymethods]
impl KdTree {
    /// A tree over a `PointCloud`, one subtree per cloud of a batch, or over an `[N, 3]` array
    /// of positions; points with a NaN or infinite coordinate are never found.
    #[new]
    fn new(points: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = points.py();
        let tree = if let Ok(cloud) = points.cast::<PointCloud>() {
            let cloud = &cloud.try_borrow()?.0;
            py.detach(|| raum::spatial::KdTree::from_cloud(cloud))
        } else {
            let data = array::read::<f32>(points, "points", &[None, Some(3)])?;
            py.detach(|| raum::spatial::KdTree::new(data.as_chunks().0))
        };
        tree.map(Self).map_err(|e| py_err(&e))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The `k` nearest points of each `[Q, 3]` query, as `[Q, k]` indices and squared
    /// distances, padded with -1 and inf where fewer than `k` points exist. Queries given as a
    /// `PointCloud` search cloud `b` of the batch only within cloud `b` of the tree.
    fn knn<'py>(&self, queries: &Bound<'py, PyAny>, k: &Bound<'_, PyAny>) -> PyResult<Arrays<'py>> {
        let k = count(k, "k")?;
        Self::padded(queries, k, |qs| self.0.knn_batch(qs, k))
    }

    /// All points within radius `r` of each `[Q, 3]` query, as flat indices and squared
    /// distances plus `[Q + 1]` offsets: query `i` found `indices[offsets[i]:offsets[i + 1]]`.
    /// Points at exactly `r` are included (`d2 <= r * r`, with `r` as float32), as in scipy.
    fn radius<'py>(
        &self,
        queries: &Bound<'py, PyAny>,
        r: &Bound<'_, PyAny>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let r = scalar::<f32>(r, "r")?;
        Self::flat(queries, |qs| self.0.radius_batch(qs, r))
    }

    /// The at most `k` nearest points within radius `r` of each `[Q, 3]` query, padded like
    /// `knn`. Points at exactly `r` are included, as in `radius`.
    fn hybrid<'py>(
        &self,
        queries: &Bound<'py, PyAny>,
        r: &Bound<'_, PyAny>,
        k: &Bound<'_, PyAny>,
    ) -> PyResult<Arrays<'py>> {
        let (r, k) = (scalar::<f32>(r, "r")?, count(k, "k")?);
        Self::padded(queries, k, |qs| self.0.hybrid_batch(qs, r, k))
    }
}

// Filters, exposed as `raum.filter`.

type Filtered<'py> = (PointCloud, Bound<'py, PyAny>);

/// Runs the filter `f` on `cloud` without the GIL; returns the kept cloud and the `[M]` int64
/// indices of its points in `cloud`.
fn filtered<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    f: impl FnOnce(&raum::PointCloud) -> raum::Result<(raum::PointCloud, Vec<u32>)> + Send,
) -> PyResult<Filtered<'py>> {
    let cloud = &cloud.0;
    let (out, kept) = py.detach(|| f(cloud)).map_err(|e| py_err(&e))?;
    let kept: Vec<i64> = kept.into_iter().map(i64::from).collect();
    Ok((PointCloud(out), copy_out(py, &kept, &[kept.len()])?))
}

/// One point per occupied voxel of side `voxel_size` metres, per cloud of the batch: the
/// centroid of the points inside. Returns the downsampled cloud, int64 `indices` and
/// `[M + 1]` int64 `offsets`: output point `v` merges the input points
/// `indices[offsets[v]:offsets[v + 1]]`, by increasing index.
///
/// Voxels are `floor(p / voxel_size)` from the origin, as in `small_gicp` (`Open3D` starts the
/// grid at the bounding-box corner), and come in the order of their first point. Normals are
/// summed and renormalised, other float attributes averaged, integer attributes such as labels
/// take their most frequent row, ties going to the smallest. Non-finite points are dropped.
/// Runs without the GIL.
#[pyfunction]
fn voxel_downsample<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    voxel_size: &Bound<'_, PyAny>,
) -> PyResult<(PointCloud, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let voxel_size = scalar::<f32>(voxel_size, "voxel_size")?;
    let cloud = &cloud.0;
    let (out, groups) = py
        .detach(|| raum::filter::voxel_downsample(cloud, voxel_size))
        .map_err(|e| py_err(&e))?;
    let indices: Vec<i64> = groups.indices.into_iter().map(i64::from).collect();
    let offsets = groups
        .offsets
        .into_iter()
        .map(i64::try_from)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        PointCloud(out),
        copy_out(py, &indices, &[indices.len()])?,
        copy_out(py, &offsets, &[offsets.len()])?,
    ))
}

/// Removes the points whose mean distance to their `k` nearest neighbours, the point itself
/// included, exceeds the mean over their cloud by more than `std_ratio` standard deviations.
/// Returns the kept cloud and the int64 indices of its points.
///
/// As `Open3D`'s `remove_statistical_outlier`, except that points exactly at the threshold and
/// the single valid point of a cloud are kept. Non-finite points are removed. Runs without the
/// GIL.
#[pyfunction]
fn remove_statistical_outliers<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    k: &Bound<'_, PyAny>,
    std_ratio: &Bound<'_, PyAny>,
) -> PyResult<Filtered<'py>> {
    let (k, std_ratio) = (count(k, "k")?, scalar::<f32>(std_ratio, "std_ratio")?);
    filtered(py, cloud, |c| {
        raum::filter::remove_statistical_outliers(c, k, std_ratio)
    })
}

/// Removes the points with fewer than `min_points` other points of their cloud within
/// `radius` metres, the radius included. Returns the kept cloud and the int64 indices of its
/// points.
///
/// `Open3D`'s `remove_radius_outlier(nb_points, radius)` counts the point itself, so it
/// matches `min_points = nb_points`, except for points at exactly the radius, which `Open3D`
/// does not count. Non-finite points are removed. Runs without the GIL.
#[pyfunction]
fn remove_radius_outliers<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    min_points: &Bound<'_, PyAny>,
    radius: &Bound<'_, PyAny>,
) -> PyResult<Filtered<'py>> {
    let min_points = count(min_points, "min_points")?;
    let radius = scalar::<f32>(radius, "radius")?;
    filtered(py, cloud, |c| {
        raum::filter::remove_radius_outliers(c, min_points, radius)
    })
}

/// Keeps the points inside the axis-aligned box from the `[3]` `min_bound` to `max_bound` in
/// metres, boundary included. Infinite bounds leave an axis open; a flat box keeps the points
/// on its plane. Returns the kept cloud and the int64 indices of its points. Runs without the
/// GIL.
#[pyfunction]
fn crop_box<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    min_bound: &Bound<'_, PyAny>,
    max_bound: &Bound<'_, PyAny>,
) -> PyResult<Filtered<'py>> {
    let lo = array::read::<f32>(min_bound, "min_bound", &[Some(3)])?;
    let hi = array::read::<f32>(max_bound, "max_bound", &[Some(3)])?;
    let (lo, hi) = ([lo[0], lo[1], lo[2]], [hi[0], hi[1], hi[2]]);
    filtered(py, cloud, |c| raum::filter::crop_box(c, lo, hi))
}

/// Keeps the points inside the box of side lengths `extents` in metres centred at the origin
/// of `pose`, a rigid transform as a homogeneous 4x4 matrix, its edges along the axes of
/// `pose`, boundary included; `Open3D`'s `OrientedBoundingBox(center, R, extent)` is the pose
/// with rotation `R` and translation `center`. Returns the kept cloud and the int64 indices of
/// its points. Runs without the GIL.
#[pyfunction]
fn crop_oriented_box<'py>(
    py: Python<'py>,
    cloud: &PointCloud,
    pose: &Bound<'_, PyAny>,
    extents: &Bound<'_, PyAny>,
) -> PyResult<Filtered<'py>> {
    let m = array::read::<f64>(pose, "pose", &[Some(4), Some(4)])?;
    let pose = raum::transform_from_matrix(&Matrix4::from_row_slice(&m)).map_err(|e| py_err(&e))?;
    let e = array::read::<f32>(extents, "extents", &[Some(3)])?;
    let e = [e[0], e[1], e[2]];
    filtered(py, cloud, |c| raum::filter::crop_oriented_box(c, &pose, e))
}

fn add_filters(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(voxel_downsample, m)?)?;
    m.add_function(wrap_pyfunction!(remove_statistical_outliers, m)?)?;
    m.add_function(wrap_pyfunction!(remove_radius_outliers, m)?)?;
    m.add_function(wrap_pyfunction!(crop_box, m)?)?;
    m.add_function(wrap_pyfunction!(crop_oriented_box, m)?)
}

/// The native module of the `raum` package.
#[pymodule]
#[pyo3(name = "_raum")]
fn raum_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PointCloud>()?;
    m.add_class::<KdTree>()?;
    octree::register(m)?;
    add_filters(m)?;
    registration::register(m)?;
    global_registration::register(m)?;
    cluster::register(m)?;
    features::register(m)?;
    region::register(m)?;
    sac::register(m)?;
    supervoxel::register(m)?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)
}
