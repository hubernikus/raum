//! Python bindings of raum, imported as `raum._raum`.

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use raum::nalgebra::Matrix4;

fn value_error(e: &raum::Error) -> PyErr {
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
        let out = py
            .import("numpy")?
            .call_method1("empty", ((self.0.len(), 3), "float32"))?;
        PyBuffer::<f32>::get(&out)?.copy_from_slice(py, data)?;
        Ok(out)
    }

    /// Applies the rigid transform given as a homogeneous 4x4 matrix, in place.
    fn transform(&mut self, py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
        let m = read_array::<f64>(matrix, "float64", &[Some(4), Some(4)])?;
        let tf = raum::transform_from_matrix(&Matrix4::from_row_slice(&m))
            .map_err(|e| value_error(&e))?;
        let cloud = &mut self.0;
        py.detach(|| cloud.transform(&tf));
        Ok(())
    }
}

/// The native module of the `raum` package.
#[pymodule]
#[pyo3(name = "_raum")]
fn raum_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PointCloud>()
}
