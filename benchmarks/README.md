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

## Speculative decoding

[`speculation.py`](speculation.py), greedy, 200 tokens per reply, three texts: a chat question, a small program, and "rewrite this code, but rename one function". Medians of 2 to 4 runs; vLLM with 5 guesses, `ngram`, and `suffix` on new questions ran once.

- **gpt-oss-20b:** both engines with the same EAGLE-3 head (RedHatAI's, made for 3 guesses).
- **Qwen2.5-7B-Instruct in 4 bits:** Ember's own format, AWQ for vLLM; Qwen2.5-0.5B-Instruct as draft model. vLLM wants its score table as long as the 7B's (152,064 rows, not 151,936), so it got a copy with rows of zeros added; the tokenizer is the same.
- **Both really guess.** vLLM's own counters: 2.3 to 3.9 tokens per check with 3 guesses, up to 5.8 with 5. Ember, counted inside the engine: 2.3 to 5.7 on gpt-oss, 1.6 to 10.9 on the 7B (most on the edit with one user).
- **`suffix` remembers earlier replies.** Our runs ask with 1, 8 and then 32 users, and the questions of the first come back. So it was also run on a server that had seen none of them; those are the numbers in the README.
  With the questions seen before, it reaches 2,221 tokens/s
  instead of 630 (7B, code, 32 users): good for a server that is asked the same again and again.

vLLM's other ways to guess, 32 users, tokens/s (chat / code / edit):

| | without | `ngram`, 5 | `suffix`, 5, new questions |
|---|---|---|---|
| gpt-oss-20b | 786 / 727 / 964 | 533 / 519 / 987 | 662 / 748 / 1,188 |
| Qwen2.5-7B, 4 bit | 1,413 / 1,376 / 1,398 | 448 / 487 / 1,642 | 529 / 630 / 2,215 |

- **Two runs of Ember are left out** (the 7B's edit with 32 users): both stood still for 5.6 s, because the first start on a new machine had not timed its kernels for that many rows. That was a bug; it is fixed, and the run after it is in the numbers.

## Do it yourself

```bash
pip install httpx "tokenizers<0.22"
ember serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --sleep-after off --max-seq 8192
python benchmarks/serving.py --server ember=http://127.0.0.1:8000 --tokenizer Qwen/Qwen2.5-1.5B-Instruct
```

Add `--server vllm=http://127.0.0.1:8001` for a second server; give each half of the GPU's memory, or run one after the other. Do not start two servers that together fill the card.

| | |
|---|---|
| [`serving.py`](serving.py) | one user's reply, many users at once, the first token of long prompts |
| [`speculation.py`](speculation.py) | speculative decoding: chat, code, and an edit that repeats its input |
| `ember bench --model MODEL` | without a server: milliseconds per step |

`ember ppl --model MODEL --quant none,q4 --text FILE` measures what fewer bits cost in quality (perplexity on a text; lower is better).
