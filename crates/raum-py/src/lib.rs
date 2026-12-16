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

/// A numpy array of `dtype` and `shape` holding a copy of `data`.
fn to_array<'py, T: Element + Copy>(
    py: Python<'py>,
    data: &[T],
    dtype: &str,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let out = py
        .import("numpy")?
        .call_method1("empty", (shape.to_vec(), dtype))?;
    PyBuffer::<T>::get(&out)?.copy_from_slice(py, data)?;
    Ok(out)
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
        to_array(py, data, "float32", &[self.0.len(), 3])
    }

    /// Copies of the named attributes, such as normals, colors and labels.
    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, attr) in self.0.attributes() {
            let array = match attr {
                raum::Attribute::F32(b) => {
                    let data = b.as_slice().map_err(|e| value_error(&e))?;
                    to_array(py, data, "float32", b.shape())?
                }
                raum::Attribute::I32(b) => {
                    let data = b.as_slice().map_err(|e| value_error(&e))?;
                    to_array(py, data, "int32", b.shape())?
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

/// The native module of the `raum` package.
#[pymodule]
#[pyo3(name = "_raum")]
fn raum_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PointCloud>()?;
    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)
}
