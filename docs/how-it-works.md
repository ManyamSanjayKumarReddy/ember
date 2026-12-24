# How it works

Ember is about 16,000 lines: Python for the logic, Rust and C++ for the CPU's kernels, CUDA C++ and Triton for the GPU's. PyTorch brings the
tensors and the remaining matrix multiplies. Comments such as "Step 82" are the numbers of the development log; each step was a prediction,
a change and a measurement. [CONCEPTS.md](CONCEPTS.md) explains every term from the basics.

## The path of a request

1. **`server.py`** takes the HTTP request, puts the messages into the model's chat template and turns the text into tokens.
2. **One worker thread** owns the models. `pool.py` decides which model is on the GPU, `engine.py` which requests are in the next step.
3. **A step** (`Engine.step`) is one pass through the model for everybody: one new token for each running reply, and a piece of the prompts that just arrived
   (*continuous batching*). New requests join at the next step; nobody waits for a batch to end.
4. **The KV cache** (`model.py`, `prefix_cache.py`) keeps what the model computed for earlier tokens, in blocks of 16 tokens. A prompt that starts like an earlier one,
   such as the next turn of a chat, takes those blocks and computes only the rest.
5. **On the GPU** a step for a given number of rows is recorded once as a *CUDA graph* and then replayed with one call. That is why the Python around it costs little.
6. **The sampler** picks the tokens, for all users at once; the text goes back as a stream.

## What makes it fast

- **4-bit weights** (`gpu_q4.py`, `kernels/q4_marlin.cu`): the weights lie in the order the GPU's tensor cores read them, so they are unpacked in registers and never in memory.
- **CPU prompts in 8-bit integers** (`rust/src/w8a8.rs`): VNNI instructions multiply 32 small numbers at once. Whole layers run in Rust in one thread pool.
- **Speculative decoding** (`speculative.py`, `drafters.py`, `eagle.py`): something cheap guesses the next tokens and the model checks all of them in one step. By default the guesses are
  copied from the text itself, which needs no second model and helps when code or a document is repeated. A smaller model or an EAGLE-3 head guesses better (`--draft`). The engine measures whether guessing pays and stops when it does not.
- **Steps ahead**: the next step is started before the last one's tokens are on the CPU.

## Sleeping models

Recorded CUDA graphs hold addresses. A model that leaves the GPU therefore keeps its *addresses* and gives back only the memory behind them (`gpu_memory.py`); on waking, new memory is put
behind the same addresses, the weights are copied back in the order the layers need them, and the first step starts while the last layers are still on their way (`sleep.py`).

## How we know that it is right

- The scores (logits) are compared with Hugging Face `transformers`; GGUF files with llama.cpp's own reader, bit for bit.
- Every fast path is compared with a slow, plain one: batched against alone, speculative against normal, after a sleep against before.
- `python -m pytest tests/test_NAME.py`, one file at a time: some files switch Triton into its interpreter, which does not go together with others in one process. Many tests need a small model in `models/`.
  The GPU tests take `DEVICE=cuda`.

## The files

| File | What it teaches |
|---|---|
| `ember/config.py` | Reading a model's architecture from `config.json` |
| `ember/model.py` | **The transformer**: RMSNorm, RoPE, grouped-query attention, KV cache, SwiGLU MLP |
| `ember/tokenizer.py` | Chat templates (Jinja) and streaming UTF-8-safe detokenization |
| `ember/sampler.py` | Temperature, top-k, top-p, min-p, repetition penalty |
| `ember/engine.py` | **Continuous batching** scheduler: `step()` advances all requests in one forward pass |
| `ember/batch.py` | One request's state machine: prefill → decode → finished; sampling, stop strings, streaming |
| `ember/prefix_cache.py` | **Prefix caching**: reuse KV caches across chat turns and requests |
| `ember/speculative.py` | **Speculative decoding**: lossless accept/reject rule, n-gram drafter, adaptive k |
| `ember/server.py` | OpenAI-compatible API, batching worker loop, SSE streaming, cancellation |
| `ember/quant.py` | Int8 weight quantization (W8A16), fusing matmuls |
| `ember/kernels/int8_linear.cpp` | **Hand-written AVX2 C++ kernel** for int8 × float32 matmul |
| `rust/src/kernels.rs` | The same decode kernel in **Rust**: `std::arch` intrinsics, rayon work stealing |
| `rust/src/w8a8.rs` | **W8A8 prefill kernel**: int8 × int8 with AVX-VNNI, 5×2 register tiles, group scales |
| `rust/src/spin.rs` | **Spinning worker pool** for decode: idle workers busy-wait so the CPU keeps its clock up |
| `rust/src/layer.rs` | **A whole transformer layer in Rust** (prompts and decode, int8 or 4-bit): norms, RoPE, KV cache, attention, SwiGLU |
| `rust/src/kquants.rs` | **4-bit kernels**: llama.cpp's Q4_K/Q6_K/Q8_0 unpacked on the fly, integer dot products (W4A8) |
| `rust/src/x8.rs` | **Q4_K repacked at load, 8 rows interleaved**: one lane per output row, 2.3× faster prompt matmuls |
| `rust/src/python.rs` | PyO3 bindings: numpy arrays in and out without copying |
| `ember/gguf.py` | **Reading GGUF files** from scratch: header, metadata, tensor table, memory-mapped data, models split across files |
| `ember/ggml_quants.py` | llama.cpp's block formats unpacked in numpy (bit-identical to llama.cpp) |
| `ember/gguf_model.py` | GGUF → our engine: config, tensor names, Llama row reordering |
| `ember/gpu_attention.py`, `gpu_fused.py`, `gpu_gemv.py` | **GPU kernels in Triton**: paged decode attention for all users, fused norms/RoPE/SwiGLU, matrix-vector product |
| `ember/gpu_q4.py` | **4-bit GPU weights**: matrix-vector kernel (1 user), tensor-core matmul (several users), unpack + cuBLAS (prompts) |
| `ember/moe.py` | **Mixture of experts**: routing, tokens grouped by expert; float and int8 |
| `ember/mxfp4.py`, `gpu_mxfp4.py` | gpt-oss's 4-bit floating-point experts: C++ on the CPU, CUDA (`kernels/mxfp4_mm.cu`, Step 106) or Triton on the GPU, where the routing never waits for the CPU |
| `ember/gpu_memory.py`, `ember/sleep.py` | **Sleep and wake**: GPU memory exchanged behind addresses that stay, so recorded CUDA graphs survive; weights copied back in layer order |
| `ember/kv_store.py` | Conversations in RAM: blocks saved when they leave the GPU, brought back per conversation |
| `ember/host_memory.py` | How much RAM is left; the unnamed file a model sleeps in without it |
| `ember/lifecycle.py`, `ember/pool.py` | One model's states (active, asleep, deep sleep, unloaded); **several models on one GPU**: who leaves, turns, fair shares |
| `ember/metrics.py` | Prometheus `/metrics` |
| `ember/quantize4.py`, `ember/q4file.py` | Choosing the 4-bit values (calibrated weighted search, GPTQ); the `ember-q4.safetensors` file |
| `ember/evaluate.py` | Perplexity: measuring accuracy on real text |
| `ember/bench.py` | Measuring prefill/decode speed and effective memory bandwidth |
| `ember/sysinfo.py` | Warns when benchmark conditions are bad (battery, busy, hot CPU) |
| `ember/__main__.py` | The CLI |
| `ember/settings.py` | One table for flags, YAML file, environment and the default file |
| `ember/hub.py`, `ember/choose.py` | Models by name from huggingface.co; which device and format |
| `ember/access.py` | API keys and limits per key |
| `ember/chat.html` | The chat page: one file, no framework |
| `ember/kernels/standalone/` | A stand-in for PyTorch's headers, so that one compiled file fits every PyTorch version |
| `ember/compiler.py`, `ember/build_kernels.py` | A C compiler for Triton; the kernels of the wheel |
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
