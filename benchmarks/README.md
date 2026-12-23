# Benchmarks

The numbers in the [README](../README.md) come from one NVIDIA L4 (24 GB) with Ember and vLLM 0.35.0 installed side by side.

## The rules

- **The same machine, in turns:** A, B, B, A. Cards get slower when they are warm, and two machines of the same type differ by several percent.
- **Over HTTP**, with one client for both servers, streaming.
- **Each at its best settings**, as far as we know them. The 4-bit vLLM model is the official AWQ version.
- **No help from the prefix cache**, except where the test is about it: each prompt starts with a number of its own.
- **Replies of fixed length** (`ignore_eos`), so that nobody wins by stopping early.
- **Medians**, of 5 runs for one user and for prompts, of 2 for the rest. Differences under about 2% are noise.
- **Losses are in the table.**

## Do it yourself

```bash
pip install httpx tokenizers
ember serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --sleep-after off
python benchmarks/serving.py --server ember=http://127.0.0.1:8000 --tokenizer Qwen/Qwen2.5-1.5B-Instruct
```

Add `--server vllm=http://127.0.0.1:8001` for a second server; give each half of the GPU's memory, or run one after the other. Do not start two servers that together fill the card.

| | |
|---|---|
| [`serving.py`](serving.py) | one user's reply, many users at once, the first token of long prompts |
| [`speculation.py`](speculation.py) | speculative decoding: chat, code, and an edit that repeats its input |
| `ember bench --model MODEL` | without a server: milliseconds per step |

`ember ppl --model MODEL --quant none,q4 --text FILE` measures what fewer bits cost in quality (perplexity on a text; lower is better).
