# Quickstart

From nothing to a coding agent that uses your own model. Steps 1 to 3 are enough to chat.

## What you need

| Part | What it must be |
|---|---|
| **System** | Linux with glibc 2.28 or newer (Debian 10, Ubuntu 20.04, RHEL 8 and later) |
| **CPU** | x86-64, from 2013 or later (AVX2) |
| **GPU** (optional) | NVIDIA, 2020 or later: RTX 30, A10, L4, A100, H100 and newer (compute capability 8.0+) |
| **Disk** | @GPU@ with a GPU, @CPU@ without; and the model: 1 to 20 GB |

## 1. Install

```bash
curl -fsSL https://ember.theskilledguru.com/install.sh | sh
```

One command, for GPU and CPU. You need no Python environment: the installer makes one for Ember alone, and puts the command `ember` where every terminal finds it.

- **It picks the right version** for your GPU and its driver, or the small CPU version.
- **It looks at the disk first.** If your home has too little room, it takes another disk that has, such as `/data`, for Ember and for the models. `EMBER_DIR=/data/ember` before `sh` chooses the place yourself.
- **Update:** run the same command again. **Remove:** `curl -fsSL https://ember.theskilledguru.com/install.sh | sh -s -- --remove`

You want to read it first, or use `pip`? [Other ways to install](#other-ways-to-install).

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
  Servers    ember ps
  Log        ember logs -f
  Stop       ember stop
```

`-d` runs it in the background, so your terminal is free, and it goes on when you close it. Without `-d` it stays in the terminal and Ctrl+C stops it.

| Command | What it does |
|---|---|
| `ember ps` | which servers are running |
| `ember logs -f` | what the server is doing now; Ctrl+C ends the view, not the server |
| `ember stop` | stops it |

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
12:04:31 #1 openai/gpt-oss-20b: started, prompt of 74 tokens
12:04:35 #1 openai/gpt-oss-20b: done in 4.1 s, read 74 tokens in 0.1 s (0 from cache), wrote 252 tokens at 63 per second
```

## 4. Connect a coding agent

In your project's folder:

```bash
ember connect opencode
opencode
```

The first line writes OpenCode's settings, the second starts OpenCode with your own model. For Aider, Cline, Continue and others: [Coding agents](agents.md). For real work take a GPU with 24 GB: an agent needs a model that can use tools, and room for long conversations.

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

[The whole file, explained](configuration.md).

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

## Other ways to install

**With pip,** if you want Ember in an environment of your own, for example to [use it inside a program](apps.md):

```bash
python3 -m venv env && . env/bin/activate      # Ubuntu and Debian may first need: sudo apt install python3-venv
pip install "ember-llm[gpu]"
```

- **No GPU:** `pip install ember-llm --extra-index-url https://download.pytorch.org/whl/cpu` gets the small CPU version of PyTorch.
- **Every new terminal** must activate the environment again (`. env/bin/activate`), or you make one link: `sudo ln -s "$PWD/env/bin/ember" /usr/local/bin/ember`
- **"No space left on device":** pip keeps a second copy of what it downloads. `pip install --no-cache-dir "ember-llm[gpu]"` does not, and an environment on another disk (`python3 -m venv /data/env`) takes the rest there.
- `[gpu]` adds a small C compiler. Ember's GPU kernels need one the first time they run; with `gcc` on the machine, `ember-llm` is enough.

**With Docker:** [the images](docker.md). **To read the installer first:** [`scripts/install.sh`](../scripts/install.sh).

Next: [what fits on your GPU](memory.md) · [all settings](configuration.md) · [Docker](docker.md) · [several models on one GPU](configuration.md#several-models)
