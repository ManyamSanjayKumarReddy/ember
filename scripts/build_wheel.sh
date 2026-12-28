#!/usr/bin/env bash
# The wheel, in dist/: Python package, C++, Rust and CUDA kernels, for every Python from 3.10 on and Linux with glibc 2.28 (2018)
# or newer. Needs Rust, podman or docker (for nvcc; no GPU), and: pip install 'maturin>=1.5,<2' ziglang auditwheel torch numpy
#   scripts/build_wheel.sh            everything
#   scripts/build_wheel.sh nocuda     without the CUDA kernels: about 1 MB; 4-bit models on a GPU then need nvcc
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
IMAGE=docker.io/nvidia/cuda:12.6.3-devel-rockylinux8          # Rocky Linux 8 has glibc 2.28
BOX=$(command -v podman || command -v docker || true)
OUT=$PWD/ember/kernels/prebuilt
unset EMBER_KERNELS_DIR
rm -rf "$OUT"; mkdir -p "$OUT"

$PY -m ember.kernels.build cpu
if [ "${1:-}" != nocuda ]; then
    [ -n "$BOX" ] || { echo "the CUDA kernels need podman or docker (or: scripts/build_wheel.sh nocuda)"; exit 1; }
    CMD=$($PY -m ember.kernels.build cuda --print /src /out/ember_q4_marlin.so)
    "$BOX" run --rm --entrypoint "" -v "$PWD/ember/kernels:/src:ro" -v "$OUT:/out" "$IMAGE" sh -c "$CMD -w"
    $PY -m ember.kernels.build cuda --stamp
fi

rm -rf dist
# (--remap-path-prefix: error messages of the Rust libraries hold the paths of the machine that built them)
RUSTFLAGS="-C target-cpu=x86-64-v3 --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}/registry/src=/rust --remap-path-prefix=$PWD=/ember" $PY -m maturin build --release --locked --zig --compatibility manylinux_2_28 --out dist
$PY -m auditwheel show dist/*.whl
ls -l dist
