//! Arrays in and out: numpy, the buffer protocol and `DLPack`.
//!
//! Every input is copied, every output is memory that Rust hands over and never touches again.
//! Sharing memory both ways is not sound: raum releases the GIL while it works, and numpy and
//! torch release it too while they write arrays, so a buffer shared with Python can change
//! while Rust reads it as `&[T]`. A read-only export does not help, because torch ignores the
//! `DLPack` read-only flag and hands out a writable tensor.

use std::any::Any;

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{
    PyBufferError, PyFloatingPointError, PyMemoryError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// An element type raum reads and writes, with its numpy names.
pub(crate) trait Dtype: Element + Copy + Send + Sync + 'static {
    /// The numpy dtype name.
    const NAME: &'static str;
    /// The array interface type string without the byte order.
    const TYPESTR: &'static str;
}

impl Dtype for f32 {
    const NAME: &'static str = "float32";
    const TYPESTR: &'static str = "f4";
}

impl Dtype for f64 {
    const NAME: &'static str = "float64";
    const TYPESTR: &'static str = "f8";
}

impl Dtype for u8 {
    const NAME: &'static str = "uint8";
    const TYPESTR: &'static str = "u1";
}

impl Dtype for i32 {
    const NAME: &'static str = "int32";
    const TYPESTR: &'static str = "i4";
}

impl Dtype for i64 {
    const NAME: &'static str = "int64";
    const TYPESTR: &'static str = "i8";
}

/// `DLPack` device types whose memory the CPU can read, as numpy accepts them: CPU, CUDA host,
/// `ROCm` host and CUDA managed memory.
const HOST_DEVICES: [i64; 4] = [1, 3, 11, 13];

fn device_name(device_type: i64) -> String {
    match device_type {
        2 => "cuda".into(),
        4 => "opencl".into(),
        7 => "vulkan".into(),
        8 => "metal".into(),
        10 => "rocm".into(),
        14 => "oneapi".into(),
        15 => "webgpu".into(),
        _ => format!("DLPack device type {device_type}"),
    }
}

/// `obj` as a numpy array, without a copy where numpy can avoid one.
///
/// Objects with `__dlpack_device__` (torch, jax, cupy) go through `DLPack`, after checking that
/// the device is the CPU: a tensor on another device raises `BufferError` instead of being
/// copied to the host behind the caller's back. A dtype that numpy cannot import, such as
/// bfloat16, raises `TypeError`.
pub(crate) fn ndarray<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = obj.py().import("numpy")?;
    if !obj.is_instance(&np.getattr("ndarray")?)? && obj.hasattr("__dlpack_device__")? {
        let (device, id): (i64, i64) = obj.call_method0("__dlpack_device__")?.extract()?;
        if !HOST_DEVICES.contains(&device) {
            return Err(PyBufferError::new_err(format!(
                "raum works on CPU memory, not {}:{id}; copy the tensor to the CPU first",
                device_name(device)
            )));
        }
        let py = obj.py();
        return np.call_method1("from_dlpack", (obj,)).map_err(|e| {
            if !e.is_instance_of::<PyBufferError>(py) {
                return e;
            }
            let dtype = obj
                .getattr("dtype")
                .map_or_else(|_| "of unknown dtype".into(), |d| d.to_string());
            PyTypeError::new_err(format!("cannot import a {dtype} tensor: {e}"))
        });
    }
    np.call_method1("asarray", (obj,))
}

/// The C-contiguous numpy array `arr` of the argument `name` as `T`.
///
/// Converts only within a kind or to a wider one (numpy's `same_kind`): float64 or integers
/// to float32, int64 to int32 when every value fits. Anything else, such as bool, floats to
/// integers, strings or complex numbers, raises `TypeError`. Finite values that would become
/// inf in float32 raise `ValueError`; inf and NaN stay.
pub(crate) fn cast<'py, T: Dtype>(
    arr: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let py = arr.py();
    let np = py.import("numpy")?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    // numpy counts bool to number as a safe cast, but bool positions or labels are a bug.
    if kind == "b" {
        return Err(unsupported(arr)?);
    }
    let size: usize = arr.getattr("size")?.extract()?;
    if T::TYPESTR.starts_with('i') && matches!(kind.as_str(), "i" | "u") && size > 0 {
        let info = np.call_method1("iinfo", (T::NAME,))?;
        let fits = arr.call_method0("min")?.ge(info.getattr("min")?)?
            && arr.call_method0("max")?.le(info.getattr("max")?)?;
        if !fits {
            return Err(PyValueError::new_err(format!(
                "{name} has values that do not fit {}",
                T::NAME
            )));
        }
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("casting", "same_kind")?;
    kwargs.set_item("copy", false)?;
    // Raises on finite values that round to inf, not on inf or NaN themselves.
    let errstate = PyDict::new(py);
    errstate.set_item("over", "raise")?;
    let astype = np
        .call_method("errstate", (), Some(&errstate))?
        .call1((arr.getattr("astype")?,))?;
    let arr = astype.call((T::NAME,), Some(&kwargs)).map_err(|e| {
        if e.is_instance_of::<PyFloatingPointError>(py) {
            PyValueError::new_err(format!(
                "{name} has finite values that overflow {}",
                T::NAME
            ))
        } else {
            e
        }
    })?;
    np.call_method1("ascontiguousarray", (arr,))
}

/// A copy of the C-contiguous `T` array `arr`, with its shape.
///
/// The copy runs in C with the GIL held; if another thread writes `arr` meanwhile, the values
/// may be torn, but Rust never holds a reference to memory Python can change.
pub(crate) fn copy<T: Dtype>(arr: &Bound<'_, PyAny>) -> PyResult<(Vec<T>, Vec<usize>)> {
    let buf = PyBuffer::<T>::get(arr)?;
    Ok((buf.to_vec(arr.py())?, buf.shape().to_vec()))
}

/// A copy of the array-like argument `name` as `T` once its shape matches `shape`, where
/// `None` takes any length.
pub(crate) fn read<T: Dtype>(
    obj: &Bound<'_, PyAny>,
    name: &str,
    shape: &[Option<usize>],
) -> PyResult<Vec<T>> {
    let (data, found) = copy::<T>(&cast::<T>(&ndarray(obj)?, name)?)?;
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
    Ok(data)
}

/// The number argument `name` as `T`, under the rules of [`cast`]: bool raises `TypeError`,
/// finite floats that overflow float32 raise `ValueError`. Numpy scalars count as numbers.
pub(crate) fn scalar<T: Dtype>(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<T> {
    let arr = ndarray(obj)?;
    if arr.getattr("ndim")?.extract::<usize>()? != 0 {
        return Err(PyTypeError::new_err(format!("{name} must be a number")));
    }
    // ascontiguousarray makes a 0-d array 1-d, so take the one value.
    Ok(copy::<T>(&cast::<T>(&arr, name)?)?.0[0])
}

/// The non-negative integer argument `name`, under the rules of [`scalar`].
pub(crate) fn count(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    to_count(scalar::<i64>(obj, name)?, name)
}

/// The integer argument `name` as a count, raising `ValueError` when it is negative.
pub(crate) fn to_count(v: i64, name: &str) -> PyResult<usize> {
    usize::try_from(v).map_err(|_| PyValueError::new_err(format!("{name} must not be negative")))
}

/// A new numpy array of `shape` holding a copy of `data`, written with the GIL held.
///
/// Unlike [`export`], numpy allocates the memory and Rust only writes it through the buffer
/// protocol, so no Rust memory is handed to Python.
pub(crate) fn copy_out<'py, T: Dtype>(
    py: Python<'py>,
    data: &[T],
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    // pyo3 buffers reject 0-d arrays, so a scalar goes through a [1] array.
    let flat: &[usize] = if shape.is_empty() { &[1] } else { shape };
    let arr = py
        .import("numpy")?
        .call_method1("empty", (PyTuple::new(py, flat)?, T::NAME))?;
    PyBuffer::<T>::get(&arr)?.copy_from_slice(py, data)?;
    if shape.is_empty() {
        return arr.call_method1("reshape", (PyTuple::empty(py),));
    }
    Ok(arr)
}

/// `n` copies of `value`, raising `MemoryError` instead of aborting when they do not fit.
pub(crate) fn filled<T: Clone>(n: Option<usize>, value: T) -> PyResult<Vec<T>> {
    let too_big = || PyMemoryError::new_err("the result does not fit in memory");
    let n = n.ok_or_else(too_big)?;
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| too_big())?;
    v.resize(n, value);
    Ok(v)
}

/// Keeps the memory of an array exported to numpy alive and describes it through the numpy
/// array interface. numpy keeps this object as the array's `base`.
#[pyclass(module = "raum", frozen)]
#[derive(Debug)]
struct Owner {
    // Never read after construction: Python owns the values from then on.
    _data: Box<dyn Any + Send + Sync>,
    address: usize,
    shape: Vec<usize>,
    typestr: String,
}

#[pymethods]
impl Owner {
    #[getter]
    fn __array_interface__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("version", 3)?;
        d.set_item("shape", PyTuple::new(py, &self.shape)?)?;
        d.set_item("typestr", &self.typestr)?;
        d.set_item("data", (self.address, false))?;
        Ok(d)
    }
}

/// A writable numpy array of `shape` that takes over `data` without a copy.
///
/// numpy and torch write through a raw address here, so this is unsafe code in effect. The owner
/// approved it on 2026-12-16 because it saves a full copy (about 28% faster kNN from Python,
/// half the peak memory). Any change to this pattern, or a new use of it, needs the owner's
/// confirmation. Every change must keep these invariants, which make it sound:
/// - The heap buffer of the `Vec` never moves: moving the `Vec` or its `Box` moves only the
///   header, and nothing can push to, reallocate or read the vector once `Owner` holds it.
///   Dropping a `Vec` of `Copy` elements only frees the buffer, it reads no element.
/// - The address comes from `as_mut_ptr` with exposed provenance, and the buffer sits behind
///   `Vec`'s raw pointer, not a reference, so foreign reads and writes break no aliasing rule.
/// - Every array numpy builds from `Owner` keeps it as `base`; views and slices keep that
///   base, and `__dlpack__` exports keep the array alive until the consumer's deleter runs.
///   `Owner` is freed only when the last of them is gone. Calling `__array_interface__`
///   again or keeping `Owner` without the array only adds such references.
/// - Python cannot create, subclass, copy, pickle or change an `Owner` (no constructor,
///   `frozen`, final), so every `Owner` describes a buffer it owns.
/// - The description is exact: native byte order, `T`'s typestr, no strides (C-contiguous),
///   and a shape whose product is checked against the length. An empty `Vec` gives a
///   dangling, aligned, non-null address that numpy never dereferences for size 0.
pub(crate) fn export<'py, T: Dtype>(
    py: Python<'py>,
    data: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    if shape.iter().try_fold(1_usize, |a, &d| a.checked_mul(d)) != Some(data.len()) {
        return Err(PyValueError::new_err(format!(
            "shape {shape:?} does not hold {} values",
            data.len()
        )));
    }
    let mut data = Box::new(data);
    // `as_mut_ptr`, not `as_ptr`: numpy may write through this address.
    let address = data.as_mut_ptr().expose_provenance();
    let order = if cfg!(target_endian = "big") {
        ">"
    } else {
        "<"
    };
    let owner = Owner {
        _data: data,
        address,
        shape: shape.to_vec(),
        typestr: format!("{order}{}", T::TYPESTR),
    };
    py.import("numpy")?.call_method1("asarray", (owner,))
}

/// `TypeError` for an array of an unsupported kind, naming its dtype.
pub(crate) fn unsupported(arr: &Bound<'_, PyAny>) -> PyResult<PyErr> {
    Ok(PyTypeError::new_err(format!(
        "unsupported dtype {}; use a float or integer array",
        arr.getattr("dtype")?
    )))
}
