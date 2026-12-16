# Ember, CPU image (BUILD_LOG Step 46, VISION F28).
#
#   docker build -t ember:cpu .
#   docker run --rm -p 8000:8000 -v ~/models:/models ember:cpu \
#       serve --model /models/qwen2.5-1.5b-instruct-q4_k_m.gguf
#
# Then use any OpenAI client with base_url="http://localhost:8000/v1".
# Runs on any x86-64 CPU with AVX2 (Intel 2013+, AMD 2015+); uses AVX-VNNI where the CPU has it.

# ---------------------------------------------------------------- builder
# Compiles the Rust kernels into a wheel. Only the wheel goes into the final image.
FROM python:3.12-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH=/root/.cargo/bin:$PATH
RUN pip install --no-cache-dir "maturin>=1.5,<2"
COPY rust /src/rust
WORKDIR /src/rust
# The repo builds for "this exact CPU" (target-cpu=native in rust/.cargo/config.toml). An image must run on other
# machines, so build for the x86-64-v3 baseline (AVX2, FMA); RUSTFLAGS overrides the config file. The AVX-VNNI kernels
# are selected at runtime, so they still run where the CPU has VNNI.
ENV RUSTFLAGS="-C target-cpu=x86-64-v3"
RUN maturin build --release --locked --out /wheels

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim-bookworm
# g++ and ninja: the int8 C++ kernel (Hugging Face models with --quant int8) is compiled for the user's own CPU on
# first use (~30 s), then cached in /home/ember/.cache (mount a volume there to keep it across containers).
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch: ~200 MB instead of the ~2.5 GB CUDA build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
# tokenizers pinned: a newer release dropped Tokenizer.token_to_id, which engine/tokenizer.py uses (Step 69).
RUN pip install --no-cache-dir numpy safetensors "tokenizers>=0.21,<0.22" jinja2 fastapi uvicorn ninja
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

RUN useradd --create-home ember
WORKDIR /app
COPY engine /app/engine
COPY tests /app/tests
USER ember
# EMBER_HOST: listen beyond the container even when `serve --model …` replaces the command below (Step 69).
ENV PYTHONUNBUFFERED=1 ENGINE_MODEL=/models/model.gguf EMBER_HOST=0.0.0.0
EXPOSE 8000
ENTRYPOINT ["python", "-m", "engine"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
