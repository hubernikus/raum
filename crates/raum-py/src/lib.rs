//! Python bindings of raum, imported as `raum._raum`.
//!
//! Array arguments take numpy arrays, anything numpy converts, and CPU tensors with
//! `__dlpack__` (torch, jax); they are always copied. Results are numpy arrays that own their
//! memory; `torch.from_dlpack` shares it. The `array` module explains why.

mod array;

use std::path::PathBuf;

use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use raum::nalgebra::Matrix4;
use raum::{Attribute, Buffer};

use crate::array::{cast, copy, export, filled, ndarray};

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
        raum::PointCloud::NORMALS | raum::PointCloud::COLORS | raum::PointCloud::COVARIANCES => {
            true
        }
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
        let m = array::read::<f32>(matrix, "matrix", &[Some(4), Some(4)])?;
        let tf =
            raum::transform_from_matrix(&Matrix4::from_row_slice(&m)).map_err(|e| py_err(&e))?;
        let cloud = &mut self.0;
        py.detach(|| cloud.transform(&tf));
        Ok(())
    }
}

/// Reads a `.ply` or `.pcd` point cloud.
#[pyfunction]
fn read(py: Python<'_>, path: PathBuf) -> PyResult<PointCloud> {
    py.detach(|| raum::io::read(path))
        .map(PointCloud)
        .map_err(|e| py_err(&e))
}

/// Writes a point cloud as `.ply` or `.pcd`, binary unless `ascii` is true.
#[pyfunction]
#[pyo3(signature = (path, cloud, *, ascii = false))]
fn write(py: Python<'_>, path: PathBuf, cloud: &PointCloud, ascii: bool) -> PyResult<()> {
    let cloud = &cloud.0;
    py.detach(|| {
        if ascii {
            raum::io::write_ascii(path, cloud)
        } else {
            raum::io::write(path, cloud)
        }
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
    fn knn<'py>(&self, queries: &Bound<'py, PyAny>, k: usize) -> PyResult<Arrays<'py>> {
        Self::padded(queries, k, |qs| self.0.knn_batch(qs, k))
    }

    /// All points within radius `r` of each `[Q, 3]` query, as flat indices and squared
    /// distances plus `[Q + 1]` offsets: query `i` found `indices[offsets[i]:offsets[i + 1]]`.
    /// Points at exactly `r` are included (`d2 <= r * r`, with `r` as float32), as in scipy.
    fn radius<'py>(
        &self,
        queries: &Bound<'py, PyAny>,
        r: f32,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (idx, d2, offsets) = Self::search(queries, |qs| {
            let lists = self.0.radius_batch(qs, r).map_err(|e| py_err(&e))?;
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

    /// The at most `k` nearest points within radius `r` of each `[Q, 3]` query, padded like
    /// `knn`. Points at exactly `r` are included, as in `radius`.
    fn hybrid<'py>(&self, queries: &Bound<'py, PyAny>, r: f32, k: usize) -> PyResult<Arrays<'py>> {
        Self::padded(queries, k, |qs| self.0.hybrid_batch(qs, r, k))
    }
}

/// The native module of the `raum` package.
#[pymodule]
#[pyo3(name = "_raum")]
fn raum_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PointCloud>()?;
    m.add_class::<KdTree>()?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)
}
