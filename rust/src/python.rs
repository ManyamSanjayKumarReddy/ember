//! The Python module `engine_rs`: a thin layer that checks shapes, borrows the
//! numpy arrays' memory (no copies; a torch tensor's `.numpy()` shares memory
//! too), releases Python's global lock, and calls the plain-Rust kernels.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
            PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{kernels, kquants, layer, pool, w8a8};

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

/// A layer weight as Python passes it: either our int8, as the tuple
/// (q int8 [n, k], scale [n], wsum [n, k/group], group), or a GGUF file's packed rows,
/// as a list of parts [(raw uint8 [rows, bytes per row], ggml type id), ...] stacked row-wise.
#[derive(FromPyObject)]
enum WArg<'py> {
    Int8((PyReadonlyArray2<'py, i8>, PyReadonlyArray1<'py, f32>, PyReadonlyArray2<'py, f32>, usize)),
    Packed(Vec<(PyReadonlyArray2<'py, u8>, u32)>),
}

impl WArg<'_> {
    fn weight(&self) -> PyResult<layer::Weight<'_>> {
        match self {
            WArg::Int8((q, scale, wsum, group)) => Ok(layer::Weight::Int8 {
                q: q.as_slice()?, scale: scale.as_slice()?, wsum: wsum.as_slice()?,
                group: *group, n: q.shape()[0], k: q.shape()[1],
            }),
            WArg::Packed(parts) => {
                let mut out = Vec::with_capacity(parts.len());
                let (mut n, mut k) = (0, None);
                for (raw, type_id) in parts {
                    let (fmt, kk) = gguf_format(*type_id, raw.shape()[1])?;
                    if k.is_some_and(|k| k != kk) {
                        return Err(PyValueError::new_err("packed parts have different widths"));
                    }
                    k = Some(kk);
                    n += raw.shape()[0];
                    out.push((raw.as_slice()?, fmt, raw.shape()[0]));
                }
                let k = k.ok_or_else(|| PyValueError::new_err("a packed weight needs at least one part"))?;
                Ok(layer::Weight::Packed { parts: out, n, k })
            }
        }
    }
}

/// One whole transformer layer (BUILD_LOG Steps 35, 41), for a prompt chunk or a decode
/// step: updates x [t, d] in place and writes keys/values into k_cache/v_cache
/// [max_seq, kv_heads, head_dim] (this layer's slice of the KV cache) at
/// positions start..start+t. cos/sin: [t, head_dim/2].
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn forward_layer<'py>(
    py: Python<'py>,
    mut x: PyReadwriteArray2<'py, f32>,
    attn_norm: PyReadonlyArray1<'py, f32>,
    wqkv: WArg<'py>,
    bqkv: Option<PyReadonlyArray1<'py, f32>>,
    wo: WArg<'py>,
    mlp_norm: PyReadonlyArray1<'py, f32>,
    w_gate_up: WArg<'py>,
    w_down: WArg<'py>,
    mut k_cache: PyReadwriteArray3<'py, f32>,
    mut v_cache: PyReadwriteArray3<'py, f32>,
    start: usize,
    cos: PyReadonlyArray2<'py, f32>,
    sin: PyReadonlyArray2<'py, f32>,
    eps: f32,
) -> PyResult<()> {
    let (t, d) = (x.shape()[0], x.shape()[1]);
    let (kv_heads, hd) = (k_cache.shape()[1], k_cache.shape()[2]);
    let (wqkv, wo, w_gate_up, w_down) = (wqkv.weight()?, wo.weight()?, w_gate_up.weight()?, w_down.weight()?);
    if hd == 0 || wo.k() % hd != 0 {
        return Err(PyValueError::new_err("wo's width must be a multiple of head_dim"));
    }
    let dims = layer::Dims { d, heads: wo.k() / hd, kv_heads, head_dim: hd, inter: w_down.k(), eps };
    let w = layer::LayerWeights {
        attn_norm: attn_norm.as_slice()?, wqkv, bqkv: bqkv.as_ref().map(|b| b.as_slice()).transpose()?,
        wo, mlp_norm: mlp_norm.as_slice()?, w_gate_up, w_down,
    };
    let (xs, kc, vc) = (x.as_slice_mut()?, k_cache.as_slice_mut()?, v_cache.as_slice_mut()?);
    let (cs, ss) = (cos.as_slice()?, sin.as_slice()?);
    py.detach(|| layer::forward_layer(xs, t, &w, dims, kc, vc, start, cs, ss))
        .map_err(PyValueError::new_err)
}

fn gguf_format(type_id: u32, row_bytes: usize) -> PyResult<(kquants::Format, usize)> {
    let fmt = kquants::Format::from_ggml(type_id)
        .ok_or_else(|| PyValueError::new_err(format!("ggml type {type_id} not supported by the Rust kernels")))?;
    if row_bytes % fmt.nbytes() != 0 {
        return Err(PyValueError::new_err(format!("{row_bytes} bytes per row isn't a whole number of {fmt:?} blocks")));
    }
    Ok((fmt, row_bytes / fmt.nbytes() * fmt.block()))
}

/// GGUF weights kept packed (Stage 8): out[m, n] = x[m, k] . W^T, W given as its raw rows
/// w uint8 [n, bytes per row] in ggml format `type_id` (8 Q8_0, 12 Q4_K, 14 Q6_K).
#[pyfunction]
fn quant_linear<'py>(py: Python<'py>, x: PyReadonlyArray2<'py, f32>, w: PyReadonlyArray2<'py, u8>,
                     type_id: u32) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (fmt, k) = gguf_format(type_id, w.shape()[1])?;
    let (m, n) = (x.shape()[0], w.shape()[0]);
    if x.shape()[1] != k {
        return Err(PyValueError::new_err(format!("x has {} columns, the weights {k}", x.shape()[1])));
    }
    let (xs, ws) = (x.as_slice()?, w.as_slice()?);
    let mut out = vec![0.0f32; m * n];
    py.detach(|| kquants::quant_linear(xs, m, ws, fmt, n, k, &mut out));
    Ok(Array2::from_shape_vec((m, n), out).expect("shape").into_pyarray(py))
}

/// Like quant_linear, but x is rounded to int8 (one scale per 32 values) and the dot products
/// are integer (AVX-VNNI): llama.cpp's approach, several times less work per weight (Step 40b).
#[pyfunction]
fn quant_linear_q8<'py>(py: Python<'py>, x: PyReadonlyArray2<'py, f32>, w: PyReadonlyArray2<'py, u8>,
                        type_id: u32) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (fmt, k) = gguf_format(type_id, w.shape()[1])?;
    let (m, n) = (x.shape()[0], w.shape()[0]);
    if x.shape()[1] != k {
        return Err(PyValueError::new_err(format!("x has {} columns, the weights {k}", x.shape()[1])));
    }
    let (xs, ws) = (x.as_slice()?, w.as_slice()?);
    let mut out = vec![0.0f32; m * n];
    py.detach(|| kquants::quant_linear_q8(xs, m, ws, fmt, n, k, &mut out));
    Ok(Array2::from_shape_vec((m, n), out).expect("shape").into_pyarray(py))
}

/// Unpack raw GGUF rows w uint8 [n, bytes per row] (ggml format `type_id`) to float32 [n, k].
#[pyfunction]
fn dequantize<'py>(py: Python<'py>, w: PyReadonlyArray2<'py, u8>, type_id: u32)
                   -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (fmt, k) = gguf_format(type_id, w.shape()[1])?;
    let n = w.shape()[0];
    let ws = w.as_slice()?;
    let mut out = vec![0.0f32; n * k];
    py.detach(|| kquants::dequantize(ws, fmt, n, k, &mut out));
    Ok(Array2::from_shape_vec((n, k), out).expect("shape").into_pyarray(py))
}

/// Seconds spent in each phase of forward_layer since the last call: [(phase, seconds)].
#[pyfunction]
fn layer_profile() -> Vec<(&'static str, f64)> {
    layer::take_profile()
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
    m.add_function(wrap_pyfunction!(forward_layer, m)?)?;
    m.add_function(wrap_pyfunction!(layer_profile, m)?)?;
    m.add_function(wrap_pyfunction!(quant_linear, m)?)?;
    m.add_function(wrap_pyfunction!(quant_linear_q8, m)?)?;
    m.add_function(wrap_pyfunction!(dequantize, m)?)?;
    m.add_function(wrap_pyfunction!(has_avx_vnni, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    Ok(())
}
