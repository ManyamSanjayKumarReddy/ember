# Models

Ember reads a model's `config.json` before it downloads the weights, and says at once if it cannot run it.

## What runs today

| Family | For example | How it was checked |
|---|---|---|
| **Qwen2.5**, Qwen2 | `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct` | measured on a GPU against vLLM, 0.5B to 7B, in 16 and 4 bits |
| **gpt-oss** | `openai/gpt-oss-20b` | measured on a GPU against vLLM, in its own 4-bit format |
| **Qwen3** | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B` | the 0.6B gives the same scores as Hugging Face `transformers`, on a CPU |
| **SmolLM2** | `HuggingFaceTB/SmolLM2-135M-Instruct` | same scores as `transformers`; runs on a CPU and a GPU |
| **Granite-MoE** | `ibm-granite/granite-3.1-1b-a400m-instruct` | same scores as `transformers`, on a CPU |
| **Llama 2 and 3** (3.1, 3.2 and 3.3 too) | `meta-llama/Llama-3.2-1B-Instruct` | same scores as `transformers`, with a small test model |
| **Mistral** 7B | `mistralai/Mistral-7B-Instruct-v0.3` | same scores as `transformers`, with a small test model |
| **Qwen3-MoE** | `Qwen/Qwen3-30B-A3B` | same scores as `transformers`, with a small test model |

"A small test model" has the family's design with random weights. It proves the mathematics, not a whole conversation. If a model of one of these families misbehaves, please open an issue.

Models that others trained further from these run too, as long as their design is unchanged.

## Forms

- **Safetensors** from huggingface.co or a folder, in 16 or 32 bits. For less memory Ember makes its own weights: 4 bits on a GPU (`--quant q4`), 8 bits on a CPU.
- **GGUF** files of Llama, Qwen2 and Qwen3 models, on a CPU. Not those of Llama 3.1 and later, which store their positions in another way: take the safetensors.
- **Not read:** ready-made AWQ, GPTQ and FP8 weights. Take the original model with `--quant q4`.

## Next

- **The Qwen3.5 family:** the first after version 0.1. Its layers carry a running state, which needs another kind of cache.

Not planned yet: models that see pictures, Gemma, DeepSeek, models for speech or for making pictures.
