# Quickstart

Install Ember, start a model and talk to it.

## What you need

| Part | What it must be |
|---|---|
| **System** | Linux with glibc 2.28 or newer (Debian 10, Ubuntu 20.04, RHEL 8 and later) |
| **Python** | 3.10 or newer |
| **CPU** | x86-64, from 2013 or later (AVX2) |
| **GPU** (optional) | NVIDIA, 2020 or later: RTX 30, A10, L4, A100, H100 and newer (compute capability 8.0+) |

## 1. Install

Make a fresh environment, then install:

```bash
python3 -m venv env && . env/bin/activate
```

On Ubuntu and Debian this may ask for one more package: `sudo apt install python3-venv`, then run the line again.

| Your machine | Command |
|---|---|
| **with an NVIDIA GPU** | `pip install "ember-llm[gpu]"` |
| **CPU only** | `pip install ember-llm --extra-index-url https://download.pytorch.org/whl/cpu` |

- On Linux, plain `pip install torch` is the CUDA build, about 3 GB with its libraries. The second command gets PyTorch's CPU build, a tenth of that.
- PyTorch's newest CUDA build needs a new driver. If `ember` says "no usable NVIDIA GPU", see [troubleshooting](troubleshooting.md).
- `[gpu]` adds a small C compiler (`ziglang`). Ember's GPU kernels need one the first time they run. If the machine has `gcc`, `pip install ember-llm` is enough.
- Nothing is compiled during the installation.

## 2. First chat

```bash
ember serve Qwen/Qwen2.5-1.5B-Instruct
```

Ember downloads the model (3 GB), says which device it chose, and serves a chat page. Open <http://localhost:8000> and say hello.

On a small CPU machine take `Qwen/Qwen2.5-0.5B-Instruct`, or for a first test `HuggingFaceTB/SmolLM2-135M-Instruct` (0.3 GB; it knows little).

In the terminal instead:

```bash
ember chat Qwen/Qwen2.5-0.5B-Instruct
ember run "Why is the sky blue?" --model Qwen/Qwen2.5-0.5B-Instruct
```

## 3. Use it

| You want to | Read |
|---|---|
| give a **coding agent** your own model | [Coding agents](agents.md) |
| **chat**, or call it from **your own program** | [Chat and your own apps](apps.md) |
| see every endpoint and field | [API](api.md) |

## 4. Choose a model

A model is a name from huggingface.co, a folder or a `.gguf` file:

| You write | You get |
|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | the newest version on huggingface.co |
| `Qwen/Qwen2.5-7B-Instruct@a09a354` | one version, by its commit |
| `Qwen/Qwen2.5-1.5B-Instruct-GGUF:q4_k_m` | a GGUF file from a repo that has several |
| `./my-model` | a folder with `config.json` and `.safetensors` files |
| `./model-q4_k_m.gguf` | a GGUF file (runs on the CPU) |

**What runs:** Llama 2 and 3, Mistral, Qwen2, Qwen2.5, Qwen3, Qwen3.5 to 3.8 (text), SmolLM; the mixture-of-experts models gpt-oss-20b, Qwen3-MoE and Granite-MoE ([how each was checked](models.md)). Ember reads the model's `config.json` first and says at once if it
does not know the architecture. Ready-made AWQ and GPTQ files are not read: Ember makes its own 4-bit weights.

**4 bits:** `--quant q4` makes the weights a quarter as large and one user's reply about 2.5 times as fast on a GPU, for a small loss of quality (Qwen2.5-1.5B: perplexity 12.36 instead of 11.72). They are made at the first start
(1 to 4 minutes) and kept in `~/.cache/ember`. When a model does not fit in 16 bits, or would leave little room for long conversations, Ember does this by itself; `--quant none` keeps 16 bits.

Next: [what fits on your GPU](memory.md) · [all settings](configuration.md) · [Docker](docker.md) · [several models on one GPU](configuration.md#several-models)
