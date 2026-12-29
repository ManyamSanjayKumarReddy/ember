# Benchmarks

What Ember does with a coding agent, and how fast it is beside vLLM, also where it loses. All of it on one NVIDIA L4 (24 GB).

## A coding agent

[OpenCode](https://opencode.ai) 1.19.6 works on a small Python project with four bugs. Ember serves the model on one NVIDIA L4 (24 GB). **One run per task: this shows that it works, it does not rank models or engines.** [Beside llama.cpp and Ollama](#beside-llamacpp-and-ollama).

| | gpt-oss-20b | Qwen3-8B, 4 bit |
|---|---|---|
| Fix the bugs | **all tests pass**, 12 steps | described the fixes, changed nothing |
| Add a feature with a test | **all tests pass**, 16 steps, 35 s | wrote it; the old bugs were still there, tests fail |
| Explain the files | done, 6 steps, 25 s | done, 4 steps, 40 s |
| Tool calls that could not be read | 0 | 0 |
| Prompt of the step before, found in the cache | all of it, at every step | all of it, at every step |
| Reading the prompt, from the second step on | 0.05 to 0.12 s | 0.05 to 0.29 s |

While it fixed the bugs, gpt-oss-20b was sent 86,208 tokens in 12 steps. Ember read 7,644 of them; the rest was known. The first step alone was 6,109.

**The same test with Qwen3.6-27B and Qwen3.5-9B,** both in 4 bits:

| | Qwen3.6-27B | Qwen3.5-9B |
|---|---|---|
| Fix the bugs | **all tests pass**, 5 steps, 280 s | **all tests pass**, 7 steps, 183 s |
| Add a feature with a test | **all tests pass**, 7 steps, 132 s | **all tests pass**, 38 steps, 213 s |
| Explain the files | done, 4 steps, 50 s | done, 4 steps, 23 s |
| Prompt of the step before, found in the cache | all of it, at every step | all of it, at every step |

This was the 9B's second run. In the first one it closed a tool call twice, Ember could not read that call, and the feature stayed unfinished. Ember reads such calls now.

**100 requests that each need a tool:**

| | gpt-oss-20b | Qwen3-8B, 4 bit |
|---|---|---|
| A proper call | **100** | 94 |
| ... of these, another tool than we expected | 12 | 2 |
| A call that is not valid: its text comes back, with the reason | 0 | 1 |
| Still thinking at the test's limit of 4,096 tokens | 0 | 5 |

## Beside llama.cpp and Ollama

The same coding tasks for all three, one after the other on one NVIDIA L4: OpenCode 1.19.6 repairs a project, adds a feature, explains the files, and our own tests check the result. Ember 0.1.0rc5 (its fixes since then are named below), llama.cpp 1.2.0, Ollama 0.40.26, each started as its own guide says for agents. gpt-oss-20b has the same weights everywhere; the 9B is `Q4_K_M` for llama.cpp and Ollama, Ember's own 4 bits for Ember.

| | Ember | llama.cpp | Ollama |
|---|---|---|---|
| gpt-oss-20b, solved | 9 of 9 | 9 of 9 | 6 of 9 |
| ... wait for the first token, from the second step on | **0.16 s** | 0.26 s | 0.39 s |
| ... writing, tokens/s | 63 | **73** | 55 |
| Qwen3.5-9B, the same sampling for all, solved | 7 of 8 | 6 of 8 | 7 of 8 |
| ... wait for the first token, from the second step on | 0.36 s | **0.25 s** | 0.28 s |
| ... writing, tokens/s | 31 | **37** | 36 |
| known text that was read again | practically none | none | practically none |

**These numbers do not rank the engines by what they solve:** it is the same model, and three or four runs per task differ by chance. With each engine's own sampling the 9B solved 9, 6 and 8 of 9.

| What users report | Ember | llama.cpp | Ollama |
|---|---|---|---|
| Two sessions in turns | nothing read again | the same | the same |
| A clock at the top of the prompt | all read again, and Ember says at which token the prompt changed | all read again | all read again |
| A tool call cut off by the token limit | its text comes back | a broken call is sent on, or nothing | nothing, once an error 500 |
| The next request, with that broken call in it | goes on ¹ | refused, error 500 | refused, error 400 |
| Started without any settings | works ¹ | works | does not: 4,096 tokens of context on this card |

¹ Fixed in 0.1.0rc6, because of this comparison. Before, Ember refused such a request too, and gave a conversation only 4,096 tokens unless told otherwise, too few for an agent's first message. With the fix, gpt-oss-20b solved 3 of 3 tasks without any settings, Qwen3.5-9B in 16 bits 2 of 3: the third ran out of time. Since rc6 the 9B starts in 4 bits on such a card.

Repeat it with any server that has an OpenAI-style address:

```bash
python benchmarks/agents.py tasks http://127.0.0.1:8000 MODEL results/ --rounds 3
python benchmarks/agents.py cases http://127.0.0.1:8000 MODEL results/ --context 65536
```

## Qwen3.5 and 3.6 beside llama.cpp

One NVIDIA L4, 4 bits: Ember's own format, `Q4_K_M` files from unsloth for llama.cpp (commit 8899c49). The better number is bold.

| | Ember, 27B | llama.cpp, 27B | Ember, 9B | llama.cpp, 9B |
|---|---|---|---|---|
| 1 user, tokens/s | 12.6 | **14.3** | 36.4 | **42.8** |
| 4 users, all tokens/s | 39.6 | **45.2** | 114.5 | **123.8** |
| 1,024-token prompt, first token | **1.99 s** | 2.26 s | **0.61 s** | 0.75 s |
| 4 users, slowest first token | 1.55 s | **1.46 s** | 0.56 s | **0.51 s** |

llama.cpp writes 8 to 18% faster; Ember reads one prompt 12 to 19% faster. The servers ran one after the other, not in turns, and we did not compare the quality of the two 4-bit formats. vLLM is not measured with these models yet.

## Results against vLLM 0.35

One NVIDIA L4 (24 GB), both servers in turns on the same card, over HTTP. Medians; the better number is bold. How it was measured: [the rules](#the-rules).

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

vLLM's column is the better of 3 and 5 guesses, row by row; Ember chooses the number itself and stops where guessing does not pay. vLLM can also copy from the text (`ngram`) or from earlier replies (`suffix`). On the edit `suffix` is its best way, better than the column above: for one user
162 tokens/s on gpt-oss-20b (Ember 166) and 282 on the 7B (Ember 424), and with 32 users it is faster than Ember on the 7B: 2,215. Where nothing repeats it is slower than no guessing at all (chat 529, code 630). More about it [below](#speculative-decoding).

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
- **`suffix` remembers earlier replies.** Our runs ask with 1, 8 and then 32 users, and the questions of the first come back. So it was also run on a server that had seen none of them; those are the numbers in the table above.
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
