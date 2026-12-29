# Troubleshooting

Ember says at the start what it chose, why, and which setting changes it. Read that line first.

| Message or problem | What to do |
|---|---|
| **no usable NVIDIA GPU**, but there is one | The driver is older than PyTorch's CUDA. Compare the "CUDA Version" that `nvidia-smi` shows with `python -c "import torch; print(torch.version.cuda)"`. Update the driver, or take a PyTorch for your CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu126` |
| **PyTorch was installed without CUDA** | `pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126` |
| **Ember's GPU kernels need a C compiler** | `pip install ziglang`, or `apt install gcc` |
| **Python.h is missing** | `apt install python3-dev` (for your Python's version), or use a Python from uv, conda or python.org |
| **this CPU has no AVX2 …** | The CPU is older than 2013, or a virtual machine hides what it can. For QEMU and Proxmox choose the CPU type `host` |
| **needs access: gated model** | Accept the licence on the model's page, then `huggingface-cli login` or set `HF_TOKEN` |
| **needs … GB more on disk** | `HF_HOME=/other/disk ember serve ...` moves the cache |
| **it does not fit on the GPU** | A smaller `--kv-cache-mb` (default 2048), `--quant q4`, or a smaller model ([Memory](memory.md)) |
| **Ember cannot run this architecture** | See the list in the [quickstart](quickstart.md#choose-a-model) |
| **AWQ or GPTQ weights** | Take the original model and `--quant q4` |
| **The prompt has … tokens, but a conversation can have …** | `--max-seq 16384`; long conversations need a larger `--kv-cache-mb` too. With one model on a GPU, Ember chooses both by itself when you leave them out. Agents often send 20,000 tokens or more |
| **Ember does not support this yet** | The request asked for structured output, tools with a model whose calls Ember cannot read, pictures, `n` above 1 or `logprobs`. Until those exist, turn them off in the client |
| **The reply stops in the middle** | Over the API the limit is 512 tokens unless the request has `max_tokens` (-1: until the model ends) or the server `--max-tokens`. The chat page has no limit but the conversation's |
| **401**, or **No API key, or a wrong one** | The server was started with a key, and the request had none. With curl: `-H "Authorization: Bearer $EMBER_API_KEY"`. In the chat page: its settings. In a new terminal `EMBER_API_KEY` is empty until you set it there again |
| **a key needs at least 16 characters** | A short key can be guessed. `export EMBER_API_KEY=$(openssl rand -hex 24)` makes a good one |
| **no Ember found at http://localhost:8000** | Ember is not running, or it has another port: `ember connect opencode --url http://localhost:9000` |
| **OpenCode does not list Ember** | Run `ember connect opencode` in the folder where you start OpenCode, then look under `/models`. It is not in OpenCode's `/connect` list ([why](agents.md#where-ember-is-in-opencodes-menus)) |
| **429** | The key is over its limit; `Retry-After` says for how many seconds |
| **address already in use** | Another program has the port, maybe an Ember that still runs. Take another one: `--port 9000` |

**The first start on a GPU is slow.** Ember compiles its kernels for your GPU and measures which of them is fastest for each matrix. That takes 30 seconds to several minutes (longest: a 4-bit model whose sizes Ember does not know yet; it then prints a line every 20 seconds), once; the results are in `~/.cache/ember` and `~/.triton`.

**The first request after a pause is slow.** The model was asleep ([sleep](api.md#sleep-and-wake)). `--sleep-after off` keeps it awake.

**Slow on a CPU.** Generation is limited by how fast the RAM is. Two or four `--threads` are often faster than all, above all on virtual machines and on laptops with two kinds of cores: try `ember bench --model MODEL --quant int8 --threads 2,4,8`.
A smaller model or a 4-bit GGUF file helps more than anything else.

**A different text for the same question at temperature 0.** Two tokens can have almost the same score, and the rounding depends on how many users are computed together. It happens rarely and is not a bug; other engines do it too.

**Report a bug:** the command, all it printed, `ember --version`, `python -c "import torch; print(torch.__version__)"`, and `nvidia-smi` if there is a GPU.
