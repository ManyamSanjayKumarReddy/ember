# Docker

The images are built from the wheel. They are not on a registry yet:

```bash
git clone https://github.com/ManyamSanjayKumarReddy/ember && cd ember
pip install "maturin>=1.5,<2" ziglang auditwheel torch numpy        # and Rust: https://rustup.rs
./build_wheel.sh                                                    # needs docker or podman; no GPU
```

**With an NVIDIA GPU** (driver 560 or newer, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
docker build -f Dockerfile.cuda -t ember:cuda .                     # 6.1 GB, most of it PyTorch's CUDA libraries
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v ember-cache:/home/ember/.cache ember:cuda serve Qwen/Qwen2.5-1.5B-Instruct
```

**On a CPU:**

```bash
docker build -t ember:cpu .                                         # 1.3 GB
docker run --rm -p 127.0.0.1:8000:8000 -v ember-cache:/home/ember/.cache ember:cpu serve Qwen/Qwen2.5-0.5B-Instruct
```

Then open <http://localhost:8000>. What comes after the image's name is a normal `ember` command.

- **The volume** `ember-cache` keeps the downloaded models, the 4-bit weights and the compiled kernels. Without it every start begins from nothing.
- **The first start takes a while:** the download, then one to three and a half minutes while Ember times its kernels on your GPU and makes the 4-bit weights. With the volume the next start of the same model takes about 10 seconds.
- **A model from your disk:** add `-v /path/to/model:/model:ro` and serve `/model`.
- **Gated models:** add `-e HF_TOKEN`.
- **For other machines:** `-p 8000:8000` instead of `127.0.0.1:8000:8000`, and `-e EMBER_API_KEY=...`: inside the container Ember always listens on all addresses.

## Compose

[`compose.yaml`](../compose.yaml) has both, with [Open WebUI](https://github.com/open-webui/open-webui) as an option:

```bash
docker compose --profile cpu up                       # or: --profile gpu
docker compose --profile cpu --profile webui up       # and Open WebUI at http://localhost:3000
```

`EMBER_MODEL` chooses the model, `EMBER_API_KEY` sets a key.
