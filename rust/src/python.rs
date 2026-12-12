//! The Python module `engine_rs`: a thin layer that checks shapes, borrows the
//! numpy arrays' memory (no copies; a torch tensor's `.numpy()` shares memory
//! too), releases Python's global lock, and calls the plain-Rust kernels.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{kernels, pool, w8a8};

/// out[m, n] = scale[n] * (x[m, :] . q[n, :]); x float32 [m, k], q int8 [n, k], scale float32 [n].
#[pyfunction]
#[pyo3(signature = (x, q, scale, chunk = kernels::DEFAULT_CHUNK))]
fn int8_linear<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    q: PyReadonlyArray2<'py, i8>,
    scale: PyReadonlyArray1<'py, f32>,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (m, k) = (x.shape()[0], x.shape()[1]);
    let n = q.shape()[0];
    if q.shape()[1] != k || scale.len() != n {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: x {:?}, q {:?}, scale {:?}", x.shape(), q.shape(), scale.shape())));
    }
    // as_slice fails (with a Python error) unless the array is contiguous.
    let (xs, qs, ss) = (x.as_slice()?, q.as_slice()?, scale.as_slice()?);
    let mut out = vec![0.0f32; m * n];
    // Release the GIL while computing: other Python threads (the HTTP server)
    // keep running.
    py.detach(|| kernels::int8_linear(xs, m, qs, ss, n, k, &mut out, chunk));
    Ok(Array2::from_shape_vec((m, n), out).expect("shape").into_pyarray(py))
}

/// Per-group sums of int8 weight rows, [n, k / group]: computed once per weight
/// matrix, needed by `w8a8_linear` to undo the +128 activation offset.
#[pyfunction]
fn w8a8_weight_sums<'py>(py: Python<'py>, q: PyReadonlyArray2<'py, i8>, group: usize)
                         -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (n, k) = (q.shape()[0], q.shape()[1]);
    if group == 0 || group % 32 != 0 || k % group != 0 {
        return Err(PyValueError::new_err(format!("k={k} must be a multiple of group={group} (a multiple of 32)")));
    }
    let sums = w8a8::weight_group_sums(q.as_slice()?, n, k, group);
    Ok(Array2::from_shape_vec((n, k / group), sums).expect("shape").into_pyarray(py))
}

/// W8A8 prefill matmul (AVX-VNNI): x float32 [m, k] is rounded to int8 with one
/// scale per `group` values, then multiplied by int8 weights q [n, k].
#[pyfunction]
fn w8a8_linear<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    q: PyReadonlyArray2<'py, i8>,
    scale: PyReadonlyArray1<'py, f32>,
    wsum: PyReadonlyArray2<'py, f32>,
    group: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (m, k) = (x.shape()[0], x.shape()[1]);
    let n = q.shape()[0];
    if q.shape()[1] != k || scale.len() != n || group == 0 || group % 32 != 0 || k % group != 0
        || wsum.shape() != [n, k / group] {
        return Err(PyValueError::new_err(format!(
            "bad shapes: x {:?}, q {:?}, scale {:?}, wsum {:?}, group {group}",
            x.shape(), q.shape(), scale.shape(), wsum.shape())));
    }
    let (xs, qs, ss, ws) = (x.as_slice()?, q.as_slice()?, scale.as_slice()?, wsum.as_slice()?);
    let mut out = vec![0.0f32; m * n];
    py.detach(|| {
        let a = w8a8::quantize_acts(xs, m, k, group);
        w8a8::w8a8_linear(&a, qs, ss, ws, n, &mut out);
    });
    Ok(Array2::from_shape_vec((m, n), out).expect("shape").into_pyarray(py))
}

/// True if this CPU has AVX-VNNI (otherwise w8a8_linear uses slow plain Rust).
#[pyfunction]
fn has_avx_vnni() -> bool {
    w8a8::has_avx_vnni()
}

/// Use `n` worker threads for Rust kernels (0 = one per logical CPU).
#[pyfunction]
fn set_threads(n: usize) {
    pool::set_threads(n);
}

/// Number of worker threads Rust kernels use.
#[pyfunction]
fn threads() -> usize {
    pool::threads()
}

#[pymodule]
fn engine_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(int8_linear, m)?)?;
    m.add_function(wrap_pyfunction!(w8a8_weight_sums, m)?)?;
    m.add_function(wrap_pyfunction!(w8a8_linear, m)?)?;
    m.add_function(wrap_pyfunction!(has_avx_vnni, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    Ok(())
}
