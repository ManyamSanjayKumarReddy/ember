# inference-engine

A small, readable LLM inference engine built from scratch for learning, and for
running local models with an OpenAI-compatible API.

- Runs Llama-family models (Llama 2/3, Mistral, Qwen2/2.5, Qwen3, SmolLM) from
  Hugging Face `safetensors` files, on the CPU.
- The transformer, KV cache, sampler, streaming detokenizer, scheduler and HTTP
  server are written by hand. PyTorch is only used for fast matrix multiplies.
- Verified against Hugging Face `transformers` (logits match to ~3e-5).

📓 **[docs/BUILD_LOG.md](docs/BUILD_LOG.md)**: the step-by-step journal of how it was built and why.

## Quick start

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

Use `--model models/<dir>` to pick a model (or set `ENGINE_MODEL`), `--temperature 0`
for deterministic output, and `--help` on any command for all options.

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

## How the code is laid out

| File | What it teaches |
|---|---|
| `engine/config.py` | Reading a model's architecture from `config.json` |
| `engine/model.py` | **The transformer**: RMSNorm, RoPE, grouped-query attention, KV cache, SwiGLU MLP |
| `engine/tokenizer.py` | Chat templates (Jinja) and streaming UTF-8-safe detokenization |
| `engine/sampler.py` | Temperature, top-k, top-p, min-p, repetition penalty |
| `engine/engine.py` | The generation loop: chunked prefill, then token-by-token decode |
| `engine/server.py` | OpenAI-compatible API, a scheduler thread, SSE streaming, cancellation |
| `engine/bench.py` | Measuring prefill/decode speed and effective memory bandwidth |
| `engine/__main__.py` | The CLI |
| `tests/test_correctness.py` | Comparing against the reference implementation |

## Current speed (i5-1334U laptop, CPU, 4 threads)

| Model | dtype | Prefill | Decode |
|---|---|---|---|
| SmolLM2-135M | float32 | ~650 tok/s | ~20 tok/s |
| Qwen2.5-0.5B | float32 | ~200 tok/s | ~9 tok/s |
| Qwen2.5-0.5B | bfloat16 | ~50 tok/s | ~15 tok/s |

Decode is limited by RAM bandwidth (~21 GB/s on this laptop): see BUILD_LOG Step 10.
Measure your own machine with 
qwen2 Qwen2.5-0.5B-Instruct | dtype=float32 threads=4
  prefill   128 tokens:    187.9 tok/s   (    681 ms)
  prefill   512 tokens:    169.5 tok/s   (   3021 ms)
  prefill  1024 tokens:    154.3 tok/s   (   6636 ms)
  decode    128 tokens:      8.7 tok/s   ( 114.3 ms/token)
  weights 1.98 GB -> effective bandwidth during decode: 17.3 GB/s.

## Roadmap

- [x] **Stage 1:** Correct engine in Python + CLI + OpenAI-compatible server
- [x] **Stage 2:** Benchmark tool; measure where time goes (dtype, threads, Python overhead)
- [ ] **Stage 3:** Int8 weight quantization: half the memory, faster decode, bigger models fit
- [ ] **Stage 4:** Prefix caching: reuse the KV cache across chat turns instead of recomputing the whole conversation
- [ ] **Stage 5:** Continuous batching + paged KV cache: serve several requests at once
- [ ] **Stage 6:** Speculative decoding: a small model drafts, the big model verifies
- [ ] **Stage 7:** Rust core with hand-written AVX2/AVX-VNNI kernels, tested against the Python reference
- [ ] **Stage 8:** Load GGUF files (the llama.cpp/Ollama format) and 4-bit weights
