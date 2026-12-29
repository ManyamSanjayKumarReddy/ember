# Quickstart

From nothing to a coding agent that uses your own model, step by step. Steps 1 to 3 are enough to chat; take the others when you need them.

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

## 2. Start a model

Ember runs in one terminal and stays open there. Take the line for your machine:

| Your machine | Command |
|---|---|
| **NVIDIA GPU, 24 GB** | `ember serve openai/gpt-oss-20b` |
| **NVIDIA GPU, 8 GB** | `ember serve Qwen/Qwen2.5-1.5B-Instruct` |
| **no GPU** | `ember serve Qwen/Qwen2.5-0.5B-Instruct` |

The first start downloads the model (14, 3 and 1 GB) and takes some minutes. It is ready when you see this line:

```
Chat page: http://localhost:8000   OpenAI-compatible API: http://localhost:8000/v1   (models: openai/gpt-oss-20b)
```

**Ctrl+C** stops it. The next start needs no download.

## 3. Say hello

Open <http://localhost:8000> in your browser and write something. Or ask from a second terminal:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

The first terminal shows what Ember is doing, with numbers only, never your text:

```
12:04:31 #1 openai/gpt-oss-20b: started, prompt of 74 tokens
12:04:35 #1 openai/gpt-oss-20b: done in 4.1 s, read 74 tokens in 0.1 s (0 from cache), wrote 252 tokens at 63 per second
```

## 4. Connect a coding agent

With Ember running, open a second terminal in your project's folder:

```bash
ember connect opencode
opencode
```

The first line writes OpenCode's settings, the second starts OpenCode with your own model. For Aider, Cline, Continue and others, and for a server with a key: [Coding agents](agents.md).

A coding agent needs a model that can use tools, and room for long conversations: take a GPU with 24 GB for real work.

## 5. Change the port

Ember listens on port 8000. If that is taken, or you want another one:

```bash
ember serve openai/gpt-oss-20b --port 9000
```

Everything moves with it: the chat page is `http://localhost:9000`, the API `http://localhost:9000/v1`, and OpenCode needs `ember connect opencode --url http://localhost:9000`.

## 6. Set a key

On your own machine you need no key: nobody else can reach Ember. Set one before you let other machines in. It must have at least 16 characters; this makes a good one:

```bash
export EMBER_API_KEY=$(openssl rand -hex 24)
echo $EMBER_API_KEY                                     # keep it: every client needs it
ember serve openai/gpt-oss-20b --host 0.0.0.0           # 0.0.0.0: other machines may connect
```

From now on every request must send the key, also your own:

```bash
curl http://localhost:8000/v1/models -H "Authorization: Bearer $EMBER_API_KEY"
```

`$EMBER_API_KEY` exists only in the terminal where you set it. In a second terminal, set it again with the same value. More: [keys](api.md#keys).

## 7. Keep your settings in a file

Instead of long commands, write a file `ember.yaml`:

```yaml
model: openai/gpt-oss-20b
port: 8000
max-tokens: 8192              # longest reply, if a request does not say
sleep-after: off              # keep the model on the GPU
```

```bash
ember config ember.yaml           # checks the file
ember serve --config ember.yaml
```

[A full file for one model, for several, and every setting](configuration.md).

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
(1 to 4 minutes) and kept in `~/.cache/ember`. When a model does not fit in 16 bits, or would leave little room for long conversations, Ember does this by itself; `--quant none` keeps 16 bits.

Next: [what fits on your GPU](memory.md) · [all settings](configuration.md) · [Docker](docker.md) · [several models on one GPU](configuration.md#several-models)
