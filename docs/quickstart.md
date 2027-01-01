# Quickstart

From nothing to a coding agent that uses your own model. Steps 1 to 3 are enough to chat.

## What you need

| Part | What it must be |
|---|---|
| **System** | Linux with glibc 2.28 or newer (Debian 10, Ubuntu 20.04, RHEL 8 and later) |
| **Python** | 3.10 or newer |
| **CPU** | x86-64, from 2013 or later (AVX2) |
| **GPU** (optional) | NVIDIA, 2020 or later: RTX 30, A10, L4, A100, H100 and newer (compute capability 8.0+) |
| **Disk** | 6 GB with a GPU, about 2 GB for the CPU version; and the model: 1 to 20 GB |

## 1. Install

Make a Python environment, then install Ember into it. With `pip`:

```bash
python3 -m venv env            # Ubuntu and Debian may first need: sudo apt install python3-venv
source env/bin/activate
pip install ember-llm
```

Or with [uv](https://docs.astral.sh/uv/), which is faster and picks the PyTorch that fits your GPU's driver:

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install ember-llm --torch-backend=auto
```

- **No GPU:** `pip install ember-llm --extra-index-url https://download.pytorch.org/whl/cpu` gets the small CPU version of PyTorch.
- **A new terminal** does not know the environment yet: run the `source` line there again. That is so for everything installed with `pip`.
- **"No space left on device":** make the environment on a larger disk, `python3 -m venv /data/env`, and install with `pip install --no-cache-dir ember-llm`: otherwise pip keeps a second copy of what it downloads.
- **You prefer containers?** [Docker](docker.md).

## 2. Start a model

| Your machine | Command |
|---|---|
| **NVIDIA GPU, 24 GB** | `ember serve openai/gpt-oss-20b -d` |
| **NVIDIA GPU, 8 GB** | `ember serve Qwen/Qwen2.5-1.5B-Instruct -d` |
| **no GPU** | `ember serve Qwen/Qwen2.5-0.5B-Instruct -d` |

The first start downloads the model (14, 3 and 1 GB) and takes some minutes. Then you see where it is and what you can do now:

```
  Ready      openai/gpt-oss-20b  conversations up to 65,536 tokens

  Chat page  http://localhost:8000
  API        http://localhost:8000/v1
  Chat here  ember chat
  OpenCode   ember connect opencode   in your project's folder; then: opencode
  Any agent  ember connect   address, model and text to copy
  Servers    ember ps
  Log        ember logs -f
  Restart    ember restart   after a change in the settings file
  Stop       ember stop
```

`-d` runs it in the background, so your terminal is free, and it goes on when you close it. Without `-d` it stays in the terminal and Ctrl+C stops it.

| Command | What it does |
|---|---|
| `ember ps` | which servers are running |
| `ember logs -f` | what the server is doing now; Ctrl+C ends the view, not the server |
| `ember logs --totals` | all requests since the start in numbers, and the three that cost the most |
| `ember stop` | stops it |
| `ember restart` | stops it and starts it again; `--config ember.yaml` gives it the settings of that file |

## 3. Say hello

```bash
ember chat
```

Or open <http://localhost:8000> in your browser, or ask over the API:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

`ember logs` shows every request, with numbers only, never your text:

```
12:04:31 #1 openai/gpt-oss-20b: started, prompt of 74 tokens, room for 65,536
12:04:35 #1 openai/gpt-oss-20b: done in 4.1 s, read 74 tokens in 0.1 s (0 from cache), wrote 252 tokens at 63 per second
```

## 4. Connect a coding agent

In your project's folder:

```bash
ember connect opencode
opencode
```

The first line writes OpenCode's settings, the second starts OpenCode with your own model. For any other agent, `ember connect` shows the address, the model and text to copy: [Coding agents](agents.md). For real work take a GPU with 24 GB: an agent needs a model that can use tools, and room for long conversations.

## 5. Keep your settings in a file

```bash
ember config > ember.yaml
```

This writes a short file. Change what you want:

```yaml
model: openai/gpt-oss-20b
host: 127.0.0.1                # 0.0.0.0 lets other machines in; then set a key
port: 8000
```

Then start it. In a folder with an `ember.yaml`, that is all you type:

```bash
ember serve -d
```

Is Ember running already? Then `ember restart --config ember.yaml` gives it the new settings. [Every line explained, and ready-made files](config-file.md).

## 6. Let other machines in

On your own machine you need no key: nobody else can reach Ember. For other machines, change two lines in `ember.yaml`. `ember config` has made a key for you already; take away the `#` in front of it:

```yaml
host: 0.0.0.0
api-key: the-key-that-is-in-your-file
```

Now every request must send the key. On this machine `ember chat` and `ember connect opencode` find it by themselves. Everywhere else you give it: [keys](api.md#keys).

## Choose a model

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
(1 to 4 minutes) and kept in `~/.cache/ember`, or in your `models-dir`. When a model does not fit in 16 bits, or would leave little room for long conversations, Ember does this by itself; `--quant none` keeps 16 bits.

Next: [what fits on your GPU](memory.md) · [the config file](config-file.md) · [Docker](docker.md) · [several models on one GPU](config-file.md#several-models)
