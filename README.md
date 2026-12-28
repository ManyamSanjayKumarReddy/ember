# Ember

**An LLM inference engine you can read.** Ember serves open models on an NVIDIA GPU or a plain CPU, with an OpenAI-compatible API and a chat page. The scheduler, the KV cache, the sampler and the fast kernels
are written from scratch in Python, Rust, C++ and CUDA, about 16,000 lines, and measured against vLLM.

```bash
pip install "ember-llm[gpu]"                 # CPU only: pip install ember-llm --extra-index-url https://download.pytorch.org/whl/cpu
ember serve Qwen/Qwen2.5-1.5B-Instruct       # downloads the model, chooses device and format
```

Or with Docker and nothing else to install:

```bash
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v ember-cache:/home/ember/.cache ghcr.io/manyamsanjaykumarreddy/ember:cuda serve Qwen/Qwen2.5-1.5B-Instruct
```

Open <http://localhost:8000> and chat, or point any OpenAI client at `http://localhost:8000/v1`. More in the **[quickstart](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/quickstart.md)**.

## What it does

- **One command from nothing to a chat.** Models by their name on huggingface.co, from a folder, or as a GGUF file. Ember says what it chose and which setting changes it.
- **Many users at once:** continuous batching, a KV cache in blocks, and prompts that start alike are read once.
- **4-bit weights** with a CUDA kernel of its own, made from the original model at the first start. gpt-oss-20b runs in its own 4-bit format on one 24 GB GPU.
- **Sleeping models:** without requests a model leaves the GPU for RAM; the next request wakes it, a 7B in half a second. Conversations survive.
- **Several models on one GPU:** those that fit stay awake, the others take turns.
- **Speculative decoding** for one or many users: copied from the text (on by default; at worst 2% slower where nothing repeats), a smaller model, or an EAGLE-3 head.
- **CPU too:** 8-bit weights or 4-bit GGUF files on Rust kernels, about as fast as llama.cpp.
- **Tool calling for agents** with Qwen2.5, Qwen3 and gpt-oss. A call that cannot be read comes back as text with the reason, never as an empty answer.
- **It says why it was slow:** every reply reports where its time went, and why a known prompt had to be read again.
- **For more than yourself:** API keys, limits per key, Prometheus metrics, one YAML file for all settings.

**Which models:** Llama 2 and 3, Mistral, Qwen2, Qwen2.5, Qwen3, SmolLM, gpt-oss-20b, Qwen3-MoE, Granite-MoE. How each was checked, and what comes next: [models](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/models.md).
**Not there yet:** structured output, images (a request for one of these gets a clear error), several GPUs, AMD GPUs, Windows and macOS.

## Results against vLLM 0.35

One NVIDIA L4 (24 GB), both servers in turns on the same card, over HTTP. Medians; the better number is bold. How it was measured, and how to do it yourself: [benchmarks](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/benchmarks/README.md).

**Qwen2.5-1.5B-Instruct** (4-bit: Ember's own format, AWQ for vLLM)

| | Ember, 16 bit | vLLM, 16 bit | Ember, 4 bit | vLLM, 4 bit |
|---|---|---|---|---|
| 1 user, tokens/s | **80.7** | 75.5 | **191** ¹ | 172.1 |
| 8 users, all tokens/s | **589** | 537 | **1,476** | 1,234 |
| 32 users | **1,895** | 1,829 | **3,621** | 3,408 |
| 128 users | **4,379** | 4,226 | 5,115 | **5,216** |
| 1,024-token prompt, first token | **65 ms** | 70 ms | 74 ms | **67 ms** |
| 4,096-token prompt, first token | **261 ms** | 278 ms | 274 ms | **271 ms** |
| 32 users with 6,000 tokens of code each, tokens/s | **1,093** | 1,013 | **1,534** | 1,346 |
| the same, median first token | 2.13 s | **1.94 s** | 2.23 s | **1.89 s** |

¹ Measured later than the rest, with the current version. It keeps the 4-bit weights on the GPU once instead of three times, which costs one user 5% (202 → 191 tokens/s on the same card). The table was first measured before that change, with 207.7 here; its other 4-bit numbers were not measured again.

**gpt-oss-20b**, in its own 4-bit format

| | Ember | vLLM |
|---|---|---|
| 1 user, tokens/s | **62.6** | 60.0 |
| 8 users, all tokens/s | **241** | 238 |
| 32 users | **680** | 665 |
| 32 users at once, first token, p95 | 810 ms | **763 ms** |
| 1,024-token prompt, first token | 191 ms | 191 ms |
| 4,096-token prompt, first token | **723 ms** | 767 ms |

With 8 and 32 users the two are within 1-2%, as much as runs differ.

**Speculative decoding, each engine with its own** (tokens/s of all users, greedy, 200 tokens; the best number of a row is bold)

| gpt-oss-20b, with the same EAGLE-3 head | Ember | Ember, guessing | vLLM | vLLM, guessing |
|---|---|---|---|---|
| chat, 1 / 8 / 32 users | 64 / 275 / 817 | 75 / **412** / 1,149 | 61 / 262 / 786 | **76** / 399 / **1,222** |
| code | 64 / 249 / 753 | **85** / 392 / 1,182 | 61 / 238 / 727 | 84 / **424** / **1,258** |
| an edit that repeats its input | 64 / 379 / 1,089 | **166** / **860** / **1,658** | 62 / 273 / 964 | 93 / 511 / 1,576 |

| Qwen2.5-7B, 4 bit, with the 0.5B as draft model | Ember | Ember, guessing | vLLM | vLLM, guessing |
|---|---|---|---|---|
| chat, 1 / 8 / 32 users | 53 / 396 / 1,292 | **72** / **507** / 1,306 | 54 / 414 / **1,413** | 63 / 485 / 1,106 |
| code | 52 / 392 / 1,273 | **136** / **826** / 1,598 | 53 / 408 / 1,376 | 124 / 791 / **1,681** |
| an edit | 52 / 395 / 1,265 | **424** / **1,655** / **1,948** | 54 / 415 / 1,398 | 133 / 891 / 1,797 |

vLLM's column is the better of 3 and 5 guesses, row by row; Ember chooses the number itself and stops where guessing does not pay. vLLM can also copy from the text (`ngram`) or from earlier replies (`suffix`). `suffix` is faster than
Ember where a text repeats and many users are there: 2,215 tokens/s for the 7B's edit with 32 users. Where nothing repeats it is slower than no guessing at all (chat 529, code 630). More in [benchmarks](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/benchmarks/README.md).

**Sleeping models, and several on one GPU** (seconds to the first token)

| | Ember | vLLM | Ollama |
|---|---|---|---|
| a sleeping 1.5B, 4 bit | **0.15** | 0.23 | 3.4 |
| a sleeping 7B, 4 bit | **0.54** | 0.73 | 4.5 |
| next turn of an 8,000-token chat after its model slept, 7B | 0.61 | – ² | 7.1 |
| three models that fit together, busy, p95 | 0.44 | **0.28** | 1.40 |
| RAM for three sleeping models | **12.7 GB** | 17.6 GB | – |

² vLLM can keep conversations in RAM through a sleep too (KV offloading with `reset_connector=False`). We have not measured it that way yet.

**Where Ember loses:**
- the first token when many long prompts arrive together (10-18% later), and for short 4-bit prompts;
- 4-bit throughput with 128 users (2%);
- the slowest answers of three awake models that share the GPU (0.44 s against 0.28);
- the 4-bit 7B without guessing: 2% with one user, 4% with 8, 9% with 32;
- speculative decoding of new text for many: 6-8% on gpt-oss-20b (32 users; code from 8 on), 5% on the 7B's code with 32; and 12% against vLLM's `suffix` method when they all edit a text;
- and vLLM runs many more models, on many GPUs, with structured output. For a large production service, use vLLM.

## Documentation

| | |
|---|---|
| [Quickstart](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/quickstart.md) | install, first chat, choosing a model |
| [Configuration](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/configuration.md) | every setting; flags, file, environment; several models |
| [API](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/api.md) | endpoints, keys and limits, sleep and wake |
| [Docker](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/docker.md) | images, compose, Open WebUI |
| [Troubleshooting](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/troubleshooting.md) | what the messages mean |
| [How it works](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/how-it-works.md) | the path of a request, and what each file does |
| [Concepts](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/CONCEPTS.md) | every term explained from the basics |
| [Examples](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/examples/README.md) | small programs for the API and the library |

## Working on it

```bash
git clone https://github.com/ManyamSanjayKumarReddy/ember && cd ember
python3 -m venv env && . env/bin/activate
pip install -e ".[dev]"                      # compiles the Rust kernels: https://rustup.rs
python -m pytest tests/test_settings.py      # one file at a time; many need models/SmolLM2-135M-Instruct
```

The C++ kernels are compiled on first use (g++ or `pip install ziglang`), the CUDA kernels too (`nvcc` 12.x). `./build_wheel.sh` makes the wheel with everything prebuilt.

## License

[Apache 2.0](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/LICENSE). [NOTICE](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/NOTICE) says whose work Ember builds on.
