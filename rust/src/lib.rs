//! Rust kernels for the inference engine (BUILD_LOG Stage 7).
//!
//! `kernels` and `pool` are plain Rust (tested with `cargo test`);
//! `python` is the thin PyO3 layer that lets the Python engine call them.

pub mod kernels;
pub mod kquants;
pub mod layer;
pub mod pool;
pub mod spin;
pub mod x8;
pub mod w8a8;

#[cfg(feature = "python")]
mod python;
