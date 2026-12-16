//! Python bindings of raum, imported as `raum._raum`.

use std::path::PathBuf;

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use raum::nalgebra::Matrix4;

fn value_error(e: &raum::Error) -> PyErr {
    if let raum::Error::Io(kind, msg) = e {
        // pyo3 maps the kind to the matching OSError subclass, such as FileNotFoundError.
        return std::io::Error::new(*kind, msg.clone()).into();
    }
    PyValueError::new_err(e.to_string())
}

/// The values of the array-like `obj`, converted to the numpy `dtype`, in C order, once its
/// shape matches `shape`, where `None` takes any length.
fn read_array<T: Element + Copy>(
    obj: &Bound<'_, PyAny>,
    dtype: &str,
    shape: &[Option<usize>],
) -> PyResult<Vec<T>> {
    let py = obj.py();
    let arr = py
        .import("numpy")?
        .call_method1("ascontiguousarray", (obj, dtype))?;
    let buf = PyBuffer::<T>::get(&arr)?;
    let found = buf.shape().to_vec();
    let fits = found.len() == shape.len()
        && found
            .iter()
            .zip(shape)
            .all(|(f, s)| s.is_none_or(|s| s == *f));
    if !fits {
        let want: Vec<_> = shape
            .iter()
            .map(|s| s.map_or("N".into(), |s| s.to_string()))
            .collect();
        return Err(PyValueError::new_err(format!(
            "expected an array of shape ({}), got {found:?}",
            want.join(", ")
        )));
    }
    buf.to_vec(py)
}

/// A point cloud: positions `[N, 3]` in metres, stored as float32.
#[pyclass(module = "raum")]
struct PointCloud(raum::PointCloud);

#[pymethods]
impl PointCloud {
    /// A cloud from an `[N, 3]` array of positions, converted to float32.
    #[new]
    fn new(positions: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = read_array::<f32>(positions, "float32", &[None, Some(3)])?;
        raum::PointCloud::new(data)
            .map(Self)
            .map_err(|e| value_error(&e))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// A float32 `[N, 3]` copy of the positions.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let data = self.0.positions().as_slice().map_err(|e| value_error(&e))?;
        new_array(py, data, &[self.0.len(), 3], "float32")
    }

    /// Copies of the named attributes, such as normals, colors and labels.
    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, attr) in self.0.attributes() {
            let array = match attr {
                raum::Attribute::F32(b) => {
                    let data = b.as_slice().map_err(|e| value_error(&e))?;
                    new_array(py, data, b.shape(), "float32")?
                }
                raum::Attribute::I32(b) => {
                    let data = b.as_slice().map_err(|e| value_error(&e))?;
                    new_array(py, data, b.shape(), "int32")?
                }
                _ => continue,
            };
            out.set_item(name, array)?;
        }
        Ok(out)
    }

    /// Applies the rigid transform given as a homogeneous 4x4 matrix, in place.
    fn transform(&mut self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
        let m = read_array::<f32>(matrix, "float32", &[Some(4), Some(4)])?;
        let tf = raum::transform_from_matrix(&Matrix4::from_row_slice(&m))
            .map_err(|e| value_error(&e))?;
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
        .map_err(|e| value_error(&e))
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
    .map_err(|e| value_error(&e))
}

/// A new numpy array of `shape` and `dtype` holding `data`.
fn new_array<'py, T: Element>(
    py: Python<'py>,
    data: &[T],
    shape: &[usize],
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let out = py
        .import("numpy")?
        .call_method1("empty", (shape.to_vec(), dtype))?;
    PyBuffer::<T>::get(&out)?.copy_from_slice(py, data)?;
    Ok(out)
}

type Arrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>);

/// A kd-tree over the points of a cloud for exact nearest-neighbor search.
///
/// Every search returns int64 indices into the points and float32 squared distances in square
/// metres, ordered by distance, ties by index.
#[pyclass(module = "raum", frozen)]
struct KdTree(raum::spatial::KdTree);

impl KdTree {
    fn queries(queries: &Bound<'_, PyAny>) -> PyResult<raum::PointCloud> {
        let data = read_array::<f32>(queries, "float32", &[None, Some(3)])?;
        raum::PointCloud::new(data).map_err(|e| value_error(&e))
    }

    /// Runs `search` without the GIL and pads its lists to `[Q, k]` with index -1 and
    /// distance inf. The arrays are allocated first so that a huge `k` raises `MemoryError`.
    fn padded(
        py: Python<'_>,
        q: usize,
        k: usize,
        search: impl FnOnce() -> raum::Result<raum::spatial::NeighborLists> + Send,
    ) -> PyResult<Arrays<'_>> {
        let numpy = py.import("numpy")?;
        let idx_out = numpy.call_method1("empty", ((q, k), "int64"))?;
        let d2_out = numpy.call_method1("empty", ((q, k), "float32"))?;
        let (idx, d2) = py
            .detach(|| {
                let lists = search()?;
                let (mut idx, mut d2) = (vec![-1_i64; q * k], vec![f32::INFINITY; q * k]);
                for i in 0..q {
                    let (found, dist) = lists.get(i).unwrap_or_default();
                    for (j, (&f, &d)) in found.iter().zip(dist).enumerate() {
                        idx[i * k + j] = i64::from(f);
                        d2[i * k + j] = d;
                    }
                }
                Ok((idx, d2))
            })
            .map_err(|e| value_error(&e))?;
        PyBuffer::<i64>::get(&idx_out)?.copy_from_slice(py, &idx)?;
        PyBuffer::<f32>::get(&d2_out)?.copy_from_slice(py, &d2)?;
        Ok((idx_out, d2_out))
    }
}

#[pymethods]
impl KdTree {
    /// A tree over a `PointCloud` or an `[N, 3]` array of positions; points with a NaN or
    /// infinite coordinate are never found.
    #[new]
    fn new(points: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = points.py();
        let tree = if let Ok(cloud) = points.extract::<PyRef<'_, PointCloud>>() {
            let cloud = &cloud.0;
            py.detach(|| raum::spatial::KdTree::from_cloud(cloud))
        } else {
            let data = read_array::<f32>(points, "float32", &[None, Some(3)])?;
            py.detach(|| raum::spatial::KdTree::new(data.as_chunks().0))
        };
        tree.map(Self).map_err(|e| value_error(&e))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The `k` nearest points of each `[Q, 3]` query, as `[Q, k]` indices and squared
    /// distances, padded with -1 and inf where fewer than `k` points exist.
    fn knn<'py>(
        &self,
        py: Python<'py>,
        queries: &Bound<'py, PyAny>,
        k: usize,
    ) -> PyResult<Arrays<'py>> {
        let qs = Self::queries(queries)?;
        Self::padded(py, qs.len(), k, || self.0.knn_batch(&qs, k))
    }

    /// All points within radius `r` of each `[Q, 3]` query, as flat indices and squared
    /// distances plus `[Q + 1]` offsets: query `i` found `indices[offsets[i]:offsets[i + 1]]`.
    /// Points at exactly `r` are included (`d2 <= r * r`, with `r` as float32), as in scipy.
    fn radius<'py>(
        &self,
        py: Python<'py>,
        queries: &Bound<'py, PyAny>,
        r: f32,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let qs = Self::queries(queries)?;
        let lists = py
            .detach(|| self.0.radius_batch(&qs, r))
            .map_err(|e| value_error(&e))?;
        let idx: Vec<i64> = lists.indices.iter().map(|&i| i64::from(i)).collect();
        let offsets = lists
            .offsets
            .iter()
            .map(|&o| i64::try_from(o))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            new_array(py, &idx, &[idx.len()], "int64")?,
            new_array(py, &lists.dist2, &[idx.len()], "float32")?,
            new_array(py, &offsets, &[offsets.len()], "int64")?,
        ))
    }

    /// The at most `k` nearest points within radius `r` of each `[Q, 3]` query, padded like
    /// `knn`. Points at exactly `r` are included, as in `radius`.
    fn hybrid<'py>(
        &self,
        py: Python<'py>,
        queries: &Bound<'py, PyAny>,
        r: f32,
        k: usize,
    ) -> PyResult<Arrays<'py>> {
        let qs = Self::queries(queries)?;
        Self::padded(py, qs.len(), k, || self.0.hybrid_batch(&qs, r, k))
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
