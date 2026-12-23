# Ember

An LLM inference engine built from scratch, for full control and for performance measured against vLLM, SGLang
and llama.cpp. It also serves as a step-by-step record of how such an engine works. Its focus: fast decoding **on both CPU and GPU**, models
that **sleep and wake in a fraction of a second** (on by default, can be switched off; conversations are kept in
CPU RAM while asleep), and **several models sharing one GPU**. It serves models on the CPU or on an NVIDIA GPU with an
OpenAI-compatible API. Sleep/wake and several models work on both.

🎯 **[docs/VISION.md](docs/VISION.md)**: why Ember exists, how "faster" is measured, and the locked feature list
and stage plan.

- Runs Llama-family models (Llama 2/3, Mistral, Qwen2/2.5, Qwen3, SmolLM) from
  Hugging Face `safetensors` files, on the CPU or an NVIDIA GPU, and from GGUF files on the CPU.
- Mixture-of-experts models: gpt-oss-20b in its own 4-bit format (13.8 GB, fits one 24 GB GPU; its thinking comes back separately as
  `reasoning_content`), Granite MoE and Qwen3-MoE.
- The transformer, KV cache, sampler, streaming detokenizer, scheduler and HTTP
  server are written by hand, and so are the main kernels: Rust and C++ on the CPU, Triton and CUDA on the GPU.
  PyTorch provides the tensors and the remaining matrix multiplies.
- Verified against Hugging Face `transformers` (logits match to ~3e-5).

📓 **[docs/BUILD_LOG.md](docs/BUILD_LOG.md)**: the step-by-step journal of how it was built and why.
📖 **[docs/CONCEPTS.md](docs/CONCEPTS.md)**: every term explained in plain language, by stage
(read a stage's section before that stage in the build log).
🗂️ **[docs/STAGE_10_AND_11.md](docs/STAGE_10_AND_11.md)**: everything since Stage 10 in one place: what was built, results, losses, how to use it.
🎓 **[docs/LEARN_STAGE_10_AND_11.md](docs/LEARN_STAGE_10_AND_11.md)**: the same steps as a study guide: every concept from the basics, the night agent's work, questions to test yourself.

## Quick start

Install (Linux, Python 3.12; these are the versions Ember is tested with). In the repo's folder:

```bash
python3.12 -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.12 .venv
pip install torch==2.7.1 numpy safetensors "tokenizers>=0.21,<0.22" jinja2 fastapi uvicorn ninja huggingface_hub
```

Then:

```bash
# download a model (any Llama/Qwen/Mistral-architecture instruct model works)
python -c "from huggingface_hub import snapshot_download as d; \
  d('Qwen/Qwen2.5-0.5B-Instruct', allow_patterns=['*.json','*.safetensors','*.txt'], \
    local_dir='models/Qwen2.5-0.5B-Instruct')"

python -m engine chat --stats                     # chat in the terminal
python -m engine run "Why is the sky blue?"       # one-shot
python -m engine serve                            # API at http://127.0.0.1:8000/v1
python tests/test_correctness.py                  # check against Hugging Face
```

Use `--model models/<dir>` to pick a model (or set `ENGINE_MODEL`), `--quant int8` for
1-byte weights (about ¼ of the RAM, 2–3× faster generation, ~0.1% accuracy cost),
`--temperature 0` for deterministic output, and `--help` on any command for all options.
The int8 kernel is C++, compiled automatically on first use (~15 s; needs `g++` and `ninja`).

**Rust kernels** (Stage 7; optional, but 2–2.6× faster prompt processing for int8 models; needs
[Rust](https://rustup.rs), and a CPU with AVX-VNNI for the fast path):
```bash
pip install ./rust                        # builds the engine_rs module (maturin, ~1 min)
python tests/test_rust_kernels.py         # checks them against the reference math
cd rust && cargo test --release           # the kernels' own unit tests
```
With it installed, `--quant int8` processes prompts with int8 activations (W8A8) and whole layers in Rust
automatically (`--prefill auto`); `--prefill w8a16` gives the exact (slower) path.

**GPU** (Stage 9; an NVIDIA GPU, with PyTorch's CUDA build, which includes Triton): `--device cuda --dtype bfloat16`
runs the model with our own kernels and CUDA graphs. Pass `--dtype bfloat16`: the default is float32, which is much
slower and never uses the 4-bit CUDA kernel. 4-bit weights (Steps 61–66) are made once and saved next to the model:
```bash
python -m engine quantize --model models/Qwen2.5-1.5B-Instruct --device cuda    # ~1 min: writes ember/q4.safetensors there
python -m engine serve --model models/Qwen2.5-1.5B-Instruct --device cuda --dtype bfloat16 --quant q4
```
Our fastest 4-bit kernel is CUDA C++. Without Docker it is compiled on the first start, which needs CUDA **12.6**'s `nvcc`
and g++ 13 (`gpu/ibox_setup.sh` installs both); without them Ember says `[ember q4 kernel] unavailable` and uses its
slower Triton kernels.

### GGUF models (llama.cpp / Ollama files)

Models split into several files (`…-00001-of-00002.gguf`, …) work too: pass the first file, keeping the others
next to it.

```bash
python -c "from huggingface_hub import hf_hub_download as d; \
  d('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf', local_dir='models/gguf')"
python -m engine chat --model models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf --stats
```
The weights stay packed in their 4/6-bit formats (Q4_K, Q6_K, Q8_0 run on Rust kernels; other formats are
converted to int8), memory-mapped from the file. Supported: Qwen2/2.5, Qwen3 and Llama-architecture files with
a byte-level BPE tokenizer. Needs the Rust module (`pip install ./rust`).

### Docker (CPU)

```bash
docker build -t ember:cpu .                       # ~3 min; image 1.4 GB (CPU-only PyTorch)
docker run --rm -p 8000:8000 -v $PWD/models/gguf:/models:ro ember:cpu \
    serve --host 0.0.0.0 --model /models/qwen2.5-1.5b-instruct-q4_k_m.gguf
docker run --rm -v $PWD/models/gguf:/models:ro ember:cpu \
    run --model /models/qwen2.5-1.5b-instruct-q4_k_m.gguf "Why is the sky blue?"
```
The image runs on any x86-64 CPU with AVX2 (Intel 2013+, AMD 2015+) and switches on the AVX-VNNI kernels where the
CPU has them. It is as fast as a native build (BUILD_LOG Step 46). Models are mounted, not built in.

### Docker (NVIDIA GPU)

```bash
docker build -f Dockerfile.cuda -t ember:cuda .   # image 5.9 GB (CUDA PyTorch)
docker run --rm --gpus all -p 8000:8000 -v $PWD/models:/models ember:cuda \
    serve --model /models/Qwen2.5-1.5B-Instruct            # bf16 on the GPU by default
# 4-bit weights (2.6x faster for one user): make them once, then serve them
docker run --rm --gpus all -v $PWD/models:/models ember:cuda \
    quantize --model /models/Qwen2.5-1.5B-Instruct --device cuda
docker run --rm --gpus all -p 8000:8000 -v $PWD/models:/models ember:cuda \
    serve --model /models/Qwen2.5-1.5B-Instruct --quant q4
```
Needs an NVIDIA driver 560+ and the NVIDIA Container Toolkit on the host. On the GPU the server warms up before it
answers (compiles the Triton kernels and records the CUDA graphs). On an L4 with empty caches it is up in ~30 s in bf16
and ~34 s in 4-bit: our CUDA kernel is prebuilt in the image, and the L4's tuning ships with the engine. Another GPU
model times its own choices on the first 4-bit start, which takes longer; they are kept in `~/.cache/ember` (mount a
volume there to keep them across containers). It serves up to 128 requests at once (`--max-batch`) and reads up to
8,192 prompt tokens per step (`--prefill-chunk`), but at most 2,048 while other users are being answered, so their text
keeps flowing (`EMBER_MIXED_CHUNK`; 0 turns the cap off). BUILD_LOG Steps 69, 79, 85, 88 and 89.

### Using the API

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
for chunk in client.chat.completions.create(
        model="Qwen2.5-0.5B-Instruct", stream=True,
        messages=[{"role": "user", "content": "Write a haiku about CPUs"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

Any app with an "OpenAI-compatible / custom base URL" setting can use it.

### Sleep and wake

After 300 s without requests the model leaves the GPU for RAM, cached conversations included; the next request wakes it.
On a CPU it leaves RAM: its weights then lie in a temporary file (as large as the model, in `~/.cache/ember`, or wherever
`EMBER_SLEEP_DIR` says; it disappears with the server), and conversations stay in RAM.
When less than a tenth of the RAM is available (`--ram-reserve-mb`), sleeping models move to files on disk entirely
(deep sleep), the longest unused first. A model that finds too little RAM while loading sleeps in such a file from the start.
`--sleep-after 60` changes the time, `--sleep-after off` switches it off. By hand:

```bash
M=http://127.0.0.1:8000/v1/models/Qwen2.5-1.5B-Instruct
curl -X POST $M/sleep           # ?deep=true: out of RAM too; also /wake, and /unload (gives all its memory back; the next request loads it again)
curl -X POST $M/sleep_after -H 'content-type: application/json' -d '{"seconds": 60}'    # null: never
curl http://127.0.0.1:8000/v1/models     # state, memory, last use
curl http://127.0.0.1:8000/metrics       # Prometheus
```

There is no access control: anyone who can reach the port can use these.

### Several models on one GPU (or CPU)

Repeat `--model`; options after a comma count for that model alone. A request picks one in its `model` field.

```bash
python -m engine serve --device cuda --dtype bfloat16 \
  --model models/Qwen2.5-1.5B-Instruct,name=big,quant=q4 --model models/Qwen2.5-0.5B-Instruct,name=small,max-batch=32
```

If they don't all fit, the one unused for longest makes room; two busy ones take turns of `--turn` seconds (default 2).
`--gpu-mb` limits what the awake models may take together.

## How the code is laid out

| File | What it teaches |
|---|---|
| `engine/config.py` | Reading a model's architecture from `config.json` |
| `engine/model.py` | **The transformer**: RMSNorm, RoPE, grouped-query attention, KV cache, SwiGLU MLP |
| `engine/tokenizer.py` | Chat templates (Jinja) and streaming UTF-8-safe detokenization |
| `engine/sampler.py` | Temperature, top-k, top-p, min-p, repetition penalty |
| `engine/engine.py` | **Continuous batching** scheduler: `step()` advances all requests in one forward pass |
| `engine/batch.py` | One request's state machine: prefill → decode → finished; sampling, stop strings, streaming |
| `engine/prefix_cache.py` | **Prefix caching**: reuse KV caches across chat turns and requests |
| `engine/speculative.py` | **Speculative decoding**: lossless accept/reject rule, n-gram drafter, adaptive k |
| `engine/server.py` | OpenAI-compatible API, batching worker loop, SSE streaming, cancellation |
| `engine/quant.py` | Int8 weight quantization (W8A16), fusing matmuls |
| `engine/kernels/int8_linear.cpp` | **Hand-written AVX2 C++ kernel** for int8 × float32 matmul |
| `rust/src/kernels.rs` | The same decode kernel in **Rust**: `std::arch` intrinsics, rayon work stealing |
| `rust/src/w8a8.rs` | **W8A8 prefill kernel**: int8 × int8 with AVX-VNNI, 5×2 register tiles, group scales |
| `rust/src/spin.rs` | **Spinning worker pool** for decode: idle workers busy-wait so the CPU keeps its clock up |
| `rust/src/layer.rs` | **A whole transformer layer in Rust** (prompts and decode, int8 or 4-bit): norms, RoPE, KV cache, attention, SwiGLU |
| `rust/src/kquants.rs` | **4-bit kernels**: llama.cpp's Q4_K/Q6_K/Q8_0 unpacked on the fly, integer dot products (W4A8) |
| `rust/src/x8.rs` | **Q4_K repacked at load, 8 rows interleaved**: one lane per output row, 2.3× faster prompt matmuls |
| `rust/src/python.rs` | PyO3 bindings: numpy arrays in and out without copying |
| `engine/gguf.py` | **Reading GGUF files** from scratch: header, metadata, tensor table, memory-mapped data, models split across files |
| `engine/ggml_quants.py` | llama.cpp's block formats unpacked in numpy (bit-identical to llama.cpp) |
| `engine/gguf_model.py` | GGUF → our engine: config, tensor names, Llama row reordering |
| `engine/gpu_attention.py`, `gpu_fused.py`, `gpu_gemv.py` | **GPU kernels in Triton** (Stage 9): paged decode attention for all users, fused norms/RoPE/SwiGLU, matrix-vector product |
| `engine/gpu_q4.py` | **4-bit GPU weights**: matrix-vector kernel (1 user), tensor-core matmul (several users), unpack + cuBLAS (prompts) |
| `engine/moe.py` | **Mixture of experts** (Stage 11): routing, tokens grouped by expert; float and int8 |
| `engine/mxfp4.py`, `gpu_mxfp4.py` | gpt-oss's 4-bit floating-point experts: C++ on the CPU, CUDA (`kernels/mxfp4_mm.cu`, Step 106) or Triton on the GPU, where the routing never waits for the CPU |
| `engine/gpu_memory.py`, `engine/sleep.py` | **Sleep and wake** (Stage 10): GPU memory exchanged behind addresses that stay, so recorded CUDA graphs survive; weights copied back in layer order |
| `engine/kv_store.py` | Conversations in RAM: blocks saved when they leave the GPU, brought back per conversation |
| `engine/host_memory.py` | How much RAM is left; the unnamed file a model sleeps in without it |
| `engine/lifecycle.py`, `engine/pool.py` | One model's states (active, asleep, deep sleep, unloaded); **several models on one GPU**: who leaves, turns, fair shares |
| `engine/metrics.py` | Prometheus `/metrics` |
| `engine/quantize4.py`, `engine/q4file.py` | Choosing the 4-bit values (calibrated weighted search, GPTQ); the `ember-q4.safetensors` file |
| `engine/evaluate.py` | Perplexity: measuring accuracy on real text |
| `engine/bench.py` | Measuring prefill/decode speed and effective memory bandwidth |
| `engine/sysinfo.py` | Warns when benchmark conditions are bad (battery, busy, hot CPU) |
| `engine/__main__.py` | The CLI |
| `tests/test_correctness.py` | Comparing against the reference implementation (and int8 vs float32) |
| `tests/test_prefix_cache.py` | Prefix cache: identical output, branching, cancellation, eviction |
| `tests/test_batching.py` | Batched vs one-at-a-time give identical text; slots; cancellation |
| `tests/test_speculative_math.py` | The accept/reject rule reproduces the target distribution; the adaptive-k policy |
| `tests/test_speculative.py` | Speculative output is identical to plain decoding (draft model and n-gram) |
| `tests/test_rust_kernels.py` | Rust kernels vs C++ and vs a float simulation; W8A8 through the model |
| `tests/test_gguf.py`, `test_ggml_quants.py` | GGUF reading and unpacking vs llama.cpp's reference, bit for bit |
| `tests/test_gguf_model.py` | A GGUF model: tokenizer and config vs Hugging Face; predictions vs the original |
| `tests/test_sleep.py`, `test_kv_store.py` | Same text and same bytes after a sleep, through RAM and through files; failing disks and reads |
| `tests/test_moe.py`, `test_gpt_oss.py` | Mixture-of-experts models and gpt-oss against Hugging Face; the expert kernels against the definition |
| `tests/test_lifecycle.py`, `test_pool.py` | Sleeping by itself, the API; several models taking turns without changing anyone's text |
| `Dockerfile` | **The `ember:cpu` image**: multi-stage build, portable CPU baseline with runtime-selected AVX-VNNI kernels |
| `Dockerfile.cuda` | **The `ember:cuda` image**: the same, plus CUDA PyTorch and Triton; GPU by default |
| `experiments/` | One-off experiments referenced from the build log (e.g. `decode_speed.py`: Rust layers vs PyTorch path; `w4a8_prefill_speed.py`: 4-bit vs int8 prompt matmuls) |

## Current speed on a GPU (NVIDIA L4, against vLLM 0.35)

Qwen2.5-1.5B-Instruct, both servers on the same L4, through the HTTP API. 4-bit is our own format against AWQ on vLLM.
Medians of interleaved runs (5 for the one-user reply and the prompts, 2 for the rest), BUILD_LOG Step 89,
2026-12-21; the better number is bold.

| | bf16 Ember | bf16 vLLM | 4-bit Ember | 4-bit vLLM |
|---|---|---|---|---|
| 1 user, long reply (tok/s) | **80.7** | 75.5 | **207.7** | 172.1 |
| 8 users, total tok/s | **589** | 537 | **1,476** | 1,234 |
| 32 users, total tok/s | **1,895** | 1,829 | **3,621** | 3,408 |
| 128 users, total tok/s | **4,379** | 4,226 | 5,115 | **5,216** |
| 1,024-token prompt, first token | **65 ms** | 70 ms | 74 ms | **67 ms** |
| 4,096-token prompt, first token | **261 ms** | 278 ms | 274 ms | **271 ms** |
| Real code: 32 users, ~6,000-token contexts, tok/s | **1,093** | 1,013 | **1,534** | 1,346 |
| Real code, median first token | 2.13 s | **1.94 s** | 2.23 s | **1.89 s** |

Where Ember is behind: the first token when many long prompts arrive together, the first token of short 4-bit prompts,
and (by 2%) 4-bit at 128 users.

**Since then (Steps 100 and 101, 2026-12-23):** 4-bit weights lie on the GPU once instead of three times (the 7B awake: 18.5 -> 9.6 GB). It costs the 1.5B with one user
5%: 191 tok/s against 202 on the same box (vLLM's 172 is from the table). The table was not measured again with it.

### gpt-oss-20b

Both servers in turns on one L4, over HTTP, medians of two runs each, BUILD_LOG Step 106, 2026-12-23.

| | Ember | vLLM 0.35 |
|---|---|---|
| 1 user, long reply (tok/s) | **62.6** | 60.0 |
| 8 users, total tok/s | **241** | 238 |
| 32 users, total tok/s | **680** | 665 |
| 32 users, first token, p95 | 810 ms | **763 ms** |
| 1,024-token prompt, first token | 191 ms | 191 ms |
| 4,096-token prompt, first token | **723 ms** | 767 ms |

With 8 and 32 users the two are within 1-2%, about as much as runs differ. Where Ember is behind: the first token when 32 users arrive together.

### Sleeping models, and several on one GPU

Seconds to the first token on the same L4 (36 GB of RAM), over HTTP, BUILD_LOG Step 97, 2026-12-22. Ember's first five rows are medians of three
runs, everything else is one run.

| | Ember | vLLM 0.35 | Ollama |
|---|---|---|---|
| Sleeping 1.5B, 4-bit | **0.15** | 0.23 | 3.4 |
| Sleeping 7B, 4-bit | **0.54** | 0.73 | 4.5 |
| Next turn of an 8,000-token chat after its model slept, 1.5B | **0.18** | 0.86 | 4.1 |
| The same, 7B | **0.61** | 3.27 | 7.1 |
| Three models that fit awake together, busy, p95 (Step 100; Ollama: Step 97) | 0.44 (1.65 before) | **0.28** (sleep mode: 3.79, Step 97) | 1.40 |
| RAM held by three sleeping models | **12.7 GB** | 17.6 GB | none kept |
| Three bf16 models larger than the GPU, busy, p95 | **3.38** | did not fit in RAM (16.9 on a box with 72 GB, Step 102, where Ember takes 3.19) | 102.8 |

Where Ember is behind: with all three models awake its slowest answers still take longer (p95 0.44 s, vLLM 0.28; the median is 0.05 s for both). The 4-bit 7B with
one user makes 51.5 tok/s (39 before Step 100), vLLM 53, Ollama 51 (both measured in Step 97, on another box).

## Current speed on a CPU (i5-1334U laptop, 2 performance-core threads)

| Model | Weights | RAM | Prefill | Decode | Perplexity |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | float32 | 1.98 GB | ~200 tok/s | ~10 tok/s | 18.88 |
| Qwen2.5-0.5B | **int8** | **0.63 GB** | ~200 tok/s | **~30 tok/s** | 18.89 |
| SmolLM2-135M | int8 | 0.16 GB | ~400 tok/s | ~50 tok/s | 19.23 |
| Qwen2.5-1.5B | int8 | 1.78 GB | ~50 tok/s (**~130** with Rust kernels) | ~10.6 tok/s | 10.37 |
| Qwen2.5-1.5B | **Q4_K_M GGUF** (packed 4-bit) | **1.11 GB** | **~90–110 tok/s** (llama.cpp: 74–83) | **~16 tok/s** (llama.cpp: 17) | 12.42* |
| Qwen2.5-3B | Q4_K_M GGUF (packed 4-bit) | 2.10 GB | **~46–53 tok/s** (llama.cpp: 37) | **~9 tok/s (= llama.cpp)** | 10.45† |
| Qwen2.5-7B | Q4_K_M GGUF, split in 2 files | 4.68 GB | **~18–21 tok/s** (llama.cpp: 15–16) | **~3.9–4.1 tok/s** (llama.cpp: 4.2) | 7.01† |

Decode is limited by RAM bandwidth (~21 GB/s on this laptop). See BUILD_LOG Steps 10–16; 4-bit: Steps 40–41;
Q4_K_M prompt speeds after the interleaved 8-row layout (Step 49), measured interleaved with llama.cpp on the same file.
*Perplexity on the full eval text, not comparable with the column above (int8 on the same text: 11.76; BUILD_LOG Step 40).
†Another test setup (512-token windows over the whole eval text): 1.5B Q4_K_M scores 13.70 on it, so 3B is 24% lower
and 7B 49% lower (BUILD_LOG Steps 43, 45).

**Multi-turn chat** (prefix caching, Qwen2.5-1.5B int8): the wait before each reply stays at ~1 s
however long the conversation gets. Without the cache it grew to 16.6 s by turn 6
(9.4× less waiting over a 6-turn chat; BUILD_LOG Step 19). The API reports reused tokens in
`usage.prompt_tokens_details.cached_tokens`.

**Several users at once** (continuous batching, Qwen2.5-1.5B int8): 8 simultaneous streams get
32 tok/s in total (3.1× one stream). 4 requests arriving together all finish in 13.7 s instead of 28.5 s,
and the last user's first word arrives after 3.2 s instead of 22.3 s (BUILD_LOG Step 24).
`python -m engine bench --quant int8 --batch 1,2,4,8` measures your machine.
Measure your own machine with `python -m engine bench --quant none,int8`.

**Speculative decoding** (Qwen2.5-1.5B int8, one user, greedy, decode tok/s; BUILD_LOG Steps 25–30).
The output is identical to plain decoding, just faster when the text is predictable:

| | chat | write code | rewrite/edit code |
|---|---|---|---|
| no speculation | 11.0 | 11.2 | 10.9 |
| `--draft ngram --spec-k 8` (adaptive) | 11.0 | 11.9 | **21.5 (2.0×)** |
| `--draft models/Qwen2.5-0.5B-Instruct` (k=4) | 10.3 | **14.4 (1.3×)** | 13.9 (1.3×) |

```bash
python -m engine chat --quant int8 --model models/Qwen2.5-1.5B-Instruct --draft ngram --spec-k 8 --stats
```
`--draft ngram` copies text the conversation already contains: free, no extra memory, and it adapts so it
never slows chat down. A draft model must share the target's tokenizer. Speculation is used when one
request is running; with several, the engine batches instead.

**Faster prompts with the Rust kernels** (Qwen2.5-1.5B int8, on AC; BUILD_LOG Steps 31–36).
Activations are rounded to int8 too (one scale per 128 values) so the matmuls run on int8 instructions, and
each whole layer runs in one Rust thread pool across all 10 cores:

| | 256-token prompt | 1024-token prompt | perplexity |
|---|---|---|---|
| `--prefill w8a16` (exact; C++ + MKL) | 4.6 s | 18.7 s | 11.76 |
| `--prefill auto` (default with `engine_rs`) | **1.75 s (2.6×)** | **8.0 s (2.3×)** | 11.82 (+0.5%) |

Generation speed is unchanged: it's limited by RAM bandwidth, not arithmetic.

## Roadmap

- [x] **Stage 1:** Correct engine in Python + CLI + OpenAI-compatible server
- [x] **Stage 2:** Benchmark tool; measure where time goes (dtype, threads, Python overhead)
- [x] **Stage 3:** Int8 weight quantization: ¼ the memory of float32, faster decode, bigger models fit
- [x] **Stage 4:** Prefix caching: reuse the KV cache across chat turns instead of recomputing the whole conversation
- [x] **Stage 5:** Continuous batching: serve several requests at once (paged KV deferred: not needed at this scale)
- [x] **Stage 6:** Speculative decoding: a small model or n-gram lookup drafts, the big model verifies (lossless, adaptive)
- [x] **Stage 7:** Rust core with hand-written AVX2/AVX-VNNI kernels, tested against the Python reference
  (Rust decode kernel ✓, W8A8 AVX-VNNI prefill ✓, whole layers in Rust ✓: 2–2.6× faster prompts)
- [x] **Stage 8:** Load GGUF files (the llama.cpp/Ollama format) and 4-bit weights
  (GGUF reader ✓, formats ✓, identical to llama.cpp ✓, packed 4-bit kernels ✓, whole layers in Rust for decode ✓:
  16.7 tok/s on Qwen-1.5B, blocked 4-bit prompt kernel ✓: 1.8× faster prompts, Qwen2.5-3B ✓,
  decode as fast as llama.cpp ✓ (spinning worker pool, one Rust call per token), split GGUF files and Qwen2.5-7B ✓,
  CPU Docker image ✓)
- [ ] **Stage 9:** GPU foundations: own 4-bit matmul and attention kernels, paged KV cache, CUDA graphs, CUDA Docker image
  (GPU part ✓: ahead of vLLM in bf16 from 1 to 128 users, 98–121% of it in 4-bit. CPU part: prompts 1.6–1.8× faster and
  ahead of llama.cpp ✓, batched 4-bit decode and paged KV built ✓; left: measuring them on the laptop, and a
  comparison with vLLM's CPU backend)
- [x] **Stage 10:** Sleep/wake on by default (keeping the KV cache) and several models sharing one GPU, on the CPU too
  (a sleeping 7B answers in 0.54 s, vLLM 0.73; three models awake on one 24 GB GPU since Step 100)
- [ ] **Stage 11:** Mixture-of-experts models and gpt-oss-20b (both work on the CPU, gpt-oss-20b also on the GPU, level with vLLM or ahead except for the first token of 32 users at once;
  open: stronger speculative decoding)
- [ ] **Stage 12:** Release v0.1: `pip install ember-llm`, `ember` command, Docker images

Details and the reasons for this order are in [docs/VISION.md](docs/VISION.md).
