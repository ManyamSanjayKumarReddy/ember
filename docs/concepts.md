# Key Concepts

Plain-language definitions of every term used in this project, grouped by the stage where
it first matters. "Step 68" or "BUILD_LOG Step 68", here and in the code's comments, is an entry
of the project's working log, which is not part of the public repository.

**Contents**

- [The big picture](#the-big-picture)
- [Stage 1: A working engine](#stage-1-a-working-engine)
- [Stage 2: Measuring speed](#stage-2-measuring-speed)
- [Stage 3: Quantization](#stage-3-quantization)
- [Stage 4: Prefix caching](#stage-4-prefix-caching)
- [Stage 5: Continuous batching](#stage-5-continuous-batching)
- [Stage 6: Speculative decoding](#stage-6-speculative-decoding)
- [Stage 7: Rust core](#stage-7-rust-core)
- [Stage 8: GGUF and 4-bit models](#stage-8-gguf-and-4-bit-models)
- [Stage 9: GPU foundations, and CPU prompt speed](#stage-9-gpu-foundations-and-cpu-prompt-speed)
- [Serving models on a GPU](#serving-models-on-a-gpu)
- [Stage 10: Sleep, wake, and several models on one GPU](#stage-10-sleep-wake-and-several-models-on-one-gpu)
- [Stage 11: Mixture of experts and gpt-oss](#stage-11-mixture-of-experts-and-gpt-oss)
- [Models with a running state: Qwen3.5 to 3.8](#models-with-a-running-state-qwen35-to-38)

---

## The big picture

What happens when you send *"What is 2+2?"* to the engine:

```
 "What is 2+2?"
      │  tokenizer + chat template
      ▼
 [151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, ...]     ← token IDs (the prompt)
      │
      │  PREFILL: run all prompt tokens through the model at once,
      │           filling the KV cache (the model's memory of the conversation)
      ▼
 logits (a score for every word in the vocabulary) ─► sampler picks "4"
      │
      │  DECODE: feed "4" back in, get the next token, and repeat
      │          one token per step until a stop token (or max_tokens)
      ▼
 "4" "." <stop>   ──► detokenized and streamed back as text: "4."
```

Everything in this project is about making some part of that picture **correct**,
**faster**, **smaller**, or able to serve **more people at once**.

---

## Stage 1: A working engine

### Model, weights, parameters
A **model** is a big mathematical function that, given some text, predicts what comes next.
Its behaviour is set by millions or billions of numbers called **weights** (also called
**parameters**), learned during training. "Qwen2.5-1.5B" has about 1.5 billion of them.
*Running* the model (**inference**) means doing the math with fixed weights; changing them is training,
which we never do.
→ On disk: `model.safetensors`. In code: loaded in `Transformer.load` (`ember/model/transformer.py`).

### Inference engine
The program that loads a model's weights and runs it efficiently to generate text. Ours is this
repository. Others: llama.cpp, Ollama, vLLM.

### Token, tokenizer, vocabulary
Models don't read letters or words; they read **tokens**, which are chunks of text such as `"Hello"`,
`" world"`, `"ing"` or `"!"`. The **tokenizer** converts text → token IDs (integers) and back. The
**vocabulary** is the full list of tokens the model knows (151,936 for Qwen; 49,152 for SmolLM).
A rough rule: 1 token ≈ ¾ of an English word.
→ `ember/model/tokenizer.py`. See Step 6.

### BPE (Byte-Pair Encoding)
The algorithm most tokenizers use: start from single bytes and repeatedly merge the most common
neighbouring pairs into new tokens. Common words become one token; rare words are split into pieces.

### Special tokens, EOS / stop tokens
Tokens that aren't normal text but act as markers, e.g. `<|im_start|>` (a message begins) and `<|im_end|>`
(a message ends). **EOS** ("end of sequence") is the token the model emits when it's done answering;
the engine stops when it sees one.
→ `Engine.stop_ids`. See Step 3 (models list stop tokens in two different files).

### Chat template
Every chat model was trained on conversations formatted in one specific way, e.g.
`<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n`. The **chat template** (a small Jinja
program shipped with the model) turns a list of `{role, content}` messages into that exact string.
The wrong format makes models noticeably worse.
→ `Tokenizer.apply_chat_template`. See Step 6.

### Prompt, completion
The **prompt** is everything given *to* the model (the formatted conversation). The **completion**
is what the model generates in reply.

### Request
**One question sent to the engine plus everything it generates in reply.** You typing a message =
1 request; two apps sending messages at the same time = 2 requests.
→ In code each request becomes a `Sequence` (`ember/engine/batch.py`, Stage 5).

### Embedding
The first step inside the model: each token ID is swapped for a list of numbers (a **vector**), e.g.
896 numbers for Qwen-0.5B, by looking up a row of the **embedding table**. From here on, the model works
on vectors, not IDs.

### Hidden size (residual stream)
The length of the vector each token is represented by inside the model (576 for SmolLM, 896 for
Qwen-0.5B, 1536 for Qwen-1.5B). Each layer reads this vector and *adds* its result back to it. That running
sum is called the **residual stream**.

### Transformer, layer
The architecture of all modern LLMs. It's a stack of identical **layers** (30 in SmolLM, 28 in
Qwen-1.5B). Each layer does two things: **attention** (look at other tokens) then an **MLP** (process
this token on its own).
→ `Transformer.forward_batch`. See Step 4.

### Attention, queries / keys / values (Q, K, V)
How a token gathers information from earlier tokens. Each token produces three vectors:
- **Query (Q):** "what am I looking for?"
- **Key (K):** "what do I contain?"
- **Value (V):** "what information do I pass on?"

Each token's query is compared with every earlier token's key (a dot product = a relevance score).
The scores become weights via softmax, and the output is the weighted mix of those tokens' values.
*Analogy:* searching a library. Your query is matched against book titles (keys), and you read the
contents (values) of the best matches.
→ `Transformer._attend`.

### Causal (masking)
A token may only attend to itself and **earlier** tokens, never later ones (it can't peek at the
future). This is enforced with a **causal mask**. An important consequence for Stage 4: a token's K and V
depend *only on the tokens before it*.

### Attention heads, GQA (Grouped-Query Attention)
Attention is split into several independent **heads** (e.g. 14 in Qwen-0.5B), each free to focus on
different things (grammar, names, …). In **GQA**, several query heads *share* one key/value head
(Qwen-0.5B: 14 query heads, 2 KV heads). That makes the KV cache 7× smaller with little quality loss.
See Step 3.

### RoPE (Rotary Position Embedding)
Attention on its own doesn't know word order. RoPE encodes each token's **position** by *rotating* its
query and key vectors by an angle that depends on the position. The dot product between two tokens then
depends on how far apart they are.
→ `apply_rope`, `build_rope_tables`.

### RMSNorm
A step that rescales a vector so its average size is about 1, keeping the numbers stable as they pass
through dozens of layers. Done before attention, before the MLP, and at the end.

### MLP / SwiGLU
The "thinking" half of each layer: two big matrix multiplies with a non-linearity in between, applied to
each token separately. **SwiGLU** is the variant these models use: `down( silu(gate(x)) × up(x) )`.
The "gate" decides how much of each "up" value passes through.

### Matrix multiplication (matmul), "linear layer"
The core operation: multiply a vector (or a stack of vectors) by a weight matrix. Almost all of the
model's time is spent here (78–94%, Step 10). A **linear layer** is one weight matrix (plus an optional bias).

### Logits, softmax, probabilities
The model's final output for a position is one score per vocabulary token: the **logits**. **Softmax**
turns those scores into probabilities that sum to 1.

### Sampling: greedy, temperature, top-k, top-p, min-p, repetition penalty
How the next token is picked from the probabilities:
- **Greedy** (temperature 0): always take the most likely token. Deterministic.
- **Temperature:** below 1 = more focused, above 1 = more random.
- **Top-k:** only consider the k most likely tokens.
- **Top-p** (nucleus): only consider the smallest set of tokens whose probabilities add up to p.
- **Min-p:** drop tokens less than min_p × (probability of the best token).
- **Repetition penalty:** make tokens already used less likely.

→ `ember/engine/sampler.py`.

### Context window (context length)
The maximum number of tokens (prompt + reply) the model can handle in **one request**. Ours defaults
to what `--max-seq` says (one model on a GPU: up to 65,536). Every request has **its own** context window. See Stage 5.

### KV cache
When generating token 500, attention needs the keys and values of tokens 1–499. Recomputing them each time
would be enormously wasteful, so we **store** each token's K and V the first time they're computed, in
the **KV cache**, and reuse them for every later token. This is *the* most important inference
optimisation. Cost: memory (about 57 KB per token for Qwen-1.5B in float32).
→ `KVCache` (`ember/kv/blocks.py`). See Steps 4–5.

### Prefill vs decode
The two phases of generating:
- **Prefill:** process all prompt tokens in **one** pass. Lots of tokens per pass, so it's fast per token.
- **Decode:** generate the reply **one token per pass**, each new token fed back in. Slow per token.

Why decode is slower per token is explained in Stage 2 (memory-bound).

### Forward pass
One run of the model on some input tokens, producing logits. Prefill is one (or a few, chunked) forward
passes; decode is one forward pass per generated token.

### Detokenization, streaming
**Detokenization** turns token IDs back into text. **Streaming** sends text to the user piece by piece as
it's generated instead of waiting for the whole answer. Subtlety: one emoji can span several tokens, so we
hold text back until a character is complete.
→ `StreamDecoder`. See Step 6.

### Number formats (dtypes): float32, bfloat16
How each number is stored. **float32** uses 4 bytes (precise). **bfloat16** uses 2 bytes (less precise,
half the memory). Models are usually shipped in bfloat16; we convert to float32 because this CPU has no
fast bfloat16 math (Step 10).

### API, server, endpoint, OpenAI-compatible
The **server** is a program listening for HTTP requests (`ember serve`). An **endpoint** is one
URL it answers, e.g. `/v1/chat/completions`. **OpenAI-compatible** means it uses the same request/response
format as OpenAI's API, so existing apps and libraries work with it just by changing the base URL.
→ `ember/server/app.py`. See Step 7.

### SSE (Server-Sent Events)
The streaming format the API uses: the server keeps the HTTP connection open and sends one
`data: {...}` line per text chunk.

### Reference implementation, verification
A known-correct implementation to compare against: Hugging Face `transformers`. We feed both the same
input and check that the numbers match to ~0.00003. A hand-written model can be subtly wrong and still
produce plausible text, so this check comes first.
→ `tests/model/test_correctness.py`. See Step 5.

---

## Stage 2: Measuring speed

### Throughput (tokens/s), latency, TTFT
- **Throughput:** how many tokens are produced per second (total, across all users).
- **Latency:** how long one user waits.
- **TTFT (time to first token):** the wait before the first word appears, mostly prefill time.

### Memory bandwidth
How fast data can move from RAM to the CPU, in GB/s. Measured on this laptop: about **21 GB/s**.

### Memory-bound vs compute-bound
A task is **memory-bound** when it spends most of its time *waiting for data* to arrive from RAM, and
**compute-bound** when it spends most of its time *doing math*. Decode is memory-bound: every token reads
*all* the weights but does little math with each. So decode speed ≈ bandwidth ÷ model size. Prefill is
compute-bound: each weight is used for many tokens.
*Analogy:* a chef who can chop fast but whose ingredients arrive slowly is "delivery-bound".
See Step 10.

### Effective bandwidth
Model size × tokens per second during decode: how close we are to the RAM's limit. 19 GB/s out of 21
means "nearly as fast as this hardware allows".

### Threads, cores, hyper-threads
A **core** is one independent processor inside the CPU. **Threads** are streams of work; we split each
matmul across several threads. **Hyper-threading** runs 2 threads on one core, and they *share* that
core's math units.

### P-cores and E-cores (hybrid CPU)
This laptop's i5 has **2 performance cores** (fast, 4.6 GHz) and **8 efficiency cores** (slower, 3.4 GHz).
Because each thread gets an equal share of the work, every step waits for the slowest thread. Adding slow
cores can make things *slower*. The engine therefore uses 1 thread per P-core (2).
See Step 16.

### Profiling, overhead
A **profiler** measures where time goes (e.g. "94% in matmuls"). **Overhead** is time spent on bookkeeping
(Python code, launching operations) rather than useful math.

### Benchmark, warm-up, noise
A **benchmark** is a repeatable speed test (`ember bench`). **Warm-up** runs are discarded
because first runs include one-time costs. Laptop timings are **noisy** (background apps, CPU frequency
changes), so we repeat runs and take the median or the minimum.

---

## Stage 3: Quantization

### Quantization
Storing weights with **fewer bits**, e.g. int8 (1 byte) instead of float32 (4 bytes): ¼ of the memory,
and since decode is memory-bound, up to ~4× faster. The cost is a small rounding error.

### int8, scale, symmetric per-channel quantization
**int8** is a whole number from −127 to 127. To store a row of weights as int8:
`scale = max(|row|) / 127`, then `q = round(weight / scale)`. To use it: `weight ≈ q × scale`.
**Per-channel** means one scale per row. **Symmetric** means zero maps to zero.
→ `quantize_rows` (`ember/quant/linear.py`).

### Group-wise quantization
One scale per *group* of e.g. 32 weights instead of per row. More accurate, because one large weight
only affects its own group. Used by llama.cpp's Q8_0 and Q4 formats (Stage 8).

### Dequantization
Converting int8 back to floats (`q × scale`) to do the math. *Where* and *how* you do it decides
whether int8 is actually fast (Step 12: the naive way was 10× slower).

### Activations, outliers
**Activations** are the intermediate values flowing through the model (as opposed to the fixed weights).
LLM activations contain a few huge **outliers**, which make them hard to quantize.

### W8A16 vs W8A8
Shorthand for the bits used for **W**eights and **A**ctivations. **W8A16:** int8 weights, activations
kept in float (what we use). **W8A8:** both int8 (what FBGEMM did, and why it failed: Step 13).

### Perplexity
How "surprised" a model is by real text it didn't write. Lower is better. We compare it before and after a
change: int8 moved it by only +0.08%.
→ `ember ppl`, `ember/cli/evaluate.py`.

### Top-1 agreement, KL divergence
Two more ways to compare a changed model against the original. **Top-1 agreement:** how often both pick
the same most-likely token. **KL divergence:** how different the full probability distributions are
(0 = identical).

### Kernel
A small, highly optimised function that does one core operation (here, the int8 matmul), usually in
C/C++/assembly.
→ `ember/kernels/int8_linear.cpp`.

### SIMD, AVX2, FMA, registers
**SIMD** ("single instruction, multiple data") means one CPU instruction works on several numbers at
once. **AVX2** is the SIMD instruction set on this CPU (8 floats at a time). **FMA** ("fused multiply-add")
computes `a × b + c` in one instruction. **Registers** are the CPU's tiny, fastest storage slots (16 SIMD
registers on AVX2).

### CPU cache (L1 / L2 / L3)
Small, very fast memory inside the CPU that keeps recently used data. L1 is tiny and fastest; L3 is
12 MB here. Data that fits in cache doesn't need RAM, which can make small benchmarks look misleadingly
fast (Step 12's "cache trap").

### Fusion
Combining several operations into one, e.g. the Q, K and V matrices stacked into one matmul. Fewer,
bigger operations mean less overhead.
See Step 15.

### Amdahl's law / "the bottleneck moved"
Speeding up one part only speeds up the share of time that part was taking. After int8 made matmuls 3×
faster, other costs (overhead, small operations) became the new bottleneck.

---

## Stage 4: Prefix caching

### Prefix, longest common prefix (LCP)
A **prefix** is the beginning of a token list. The **longest common prefix** of two prompts is how many
tokens they share from the start before they differ.

### Prefix caching
Keep the KV cache of a finished request. When a new prompt starts with the same tokens, reuse that part
of the cache and compute only the rest. This is valid because of **causality**: a token's K/V depend
only on the tokens before it, so the shared beginning has identical K/V.
*Analogy:* re-reading a book you already read up to chapter 5. Pick up from your bookmark instead of
starting over.
→ `ember/kv/prefix_cache.py`. See Steps 18–19.

### Multi-turn conversation
A chat with several back-and-forth messages. Each turn's prompt = the whole conversation so far, so
consecutive turns share a long prefix, which is the perfect case for prefix caching.

### Cache hit, cached tokens
A **hit** is when a stored entry matches the start of the new prompt. **Cached tokens** is how many
prompt tokens were reused instead of computed (reported in the API's `usage.prompt_tokens_details`).

### LRU eviction, memory budget
The cache has a size limit (`--prefix-cache-mb`). When full, it removes (**evicts**) the **L**east
**R**ecently **U**sed entry first.

### In place vs copy
If a new prompt continues most of a cached entry, the engine takes that cache over (**in place**). If it
shares only a short start (e.g. the same system prompt in a different conversation), it **copies** the
shared part, so the other conversation's cache stays usable.

---

## Stage 5: Continuous batching

### Request vs Sequence
A **request** is the user-facing idea (one question + its reply). A **Sequence** is the engine's internal
object tracking one request: its prompt, generated tokens, KV cache, sampler, and its state
(prefilling → decoding → finished).
→ `ember/engine/batch.py`.

### Batch, batch size
A **batch** is the group of requests the engine processes **together in one forward pass**. The
**batch size** is how many. `--max-batch 8` allows up to 8; extra requests wait their turn.
*Analogy:* a bus. Each passenger is a request, and one trip (step) produces one token for everyone on
board. Driving the route (reading the weights from RAM) costs about the same with 1 or 4 passengers.

### Step (iteration)
One forward pass that advances *every* running request: decoding requests get 1 new token each, and
prefilling requests process a chunk of their prompt.
→ `Engine.step()`.

### Static vs continuous batching
**Static batching** starts a group of requests together and accepts no new ones until all have finished
(a bus that only departs when full and won't stop until everyone reaches the end). **Continuous
batching** lets requests **join and leave between every step**.

### Scheduler
The logic deciding, each step, which requests run and how many tokens each contributes.

### Chunked prefill
A long new prompt is processed a **chunk** at a time (e.g. 256 tokens per step), mixed in with other
users' decode tokens, so it doesn't freeze everyone else's streaming.

### Flattened batching
The new tokens of all requests are stacked into one matrix so every matmul runs **once** for everyone.
Only attention is done per request.

### Separate context per request
Requests in a batch **share only the model weights** and the forward pass. Each has its **own** KV
cache, positions and context window (4096 tokens *each*). Attention is computed per request, so no
request can see another's tokens. The batching test proves it: batched and one-at-a-time text are identical.

### KV memory per request
Because each request has its own KV cache, RAM use grows with the number of users × the length of
their contexts (Qwen-1.5B: ~57 KB/token, so 4 users × 4096 tokens ≈ 940 MB). This also limits batch size.

### Throughput vs latency trade-off, fairness
Batching raises **total** throughput and spreads waiting fairly (4 users all got their first word after
3.2 s instead of 1.2 / 8.4 / 15.1 / 22.3 s), but the first user waits a bit longer than if they had been
alone.

### Paged KV cache (PagedAttention)
vLLM's technique of storing the KV cache in fixed-size blocks, like pages in an operating system, to
avoid wasted memory with hundreds of users and to share blocks between requests. Deferred here: there's no
measured need at a handful of users.

### Work stealing
A way to share work among threads unevenly: fast threads that finish early "steal" chunks from slow ones,
instead of every thread getting an equal share. It would let the slow E-cores help without holding back
the P-cores. Planned for Stage 7.

---

## Stage 6: Speculative decoding

### The idea
Decode is memory-bound: checking **5 tokens** in one forward pass costs about the same as generating
**1** (the weights are read once either way; the batching results showed this). So:
1. A small, fast **draft model** quickly guesses the next few tokens.
2. The big **target model** checks all the guesses in **one** forward pass.
3. Keep the guesses it agrees with, plus one token of its own. Repeat.

If the draft is right most of the time, you get several tokens for roughly the price of one big-model step.
*Analogy:* a junior writer drafts a sentence and a senior editor approves it in one read instead of
writing every word themselves.

### Draft model, target model
The **target** is the model whose quality you want (Qwen-1.5B). The **draft** is a much smaller, faster
model (Qwen-0.5B). They must use the **same tokenizer**, so their token IDs mean the same thing.

### Speculation length (k)
How many tokens the draft guesses per round. Too few wastes the opportunity; too many wastes work when an
early guess is wrong.

### Verification, acceptance rate
**Verification** is the target model's single forward pass over the draft's guesses. The **acceptance
rate** is the fraction of guessed tokens the target agrees with. It decides the speed-up.

### Lossless (rejection sampling)
With greedy decoding, accepting a guess only when the target would have picked the same token gives
**exactly** the target model's output, just faster. With random sampling, a technique called **rejection
sampling** keeps the output distribution mathematically identical to the target's. Either way, quality is
unchanged.

### Prompt-lookup (n-gram) decoding
A draft-free variant: guess the next tokens by finding the current text earlier in the prompt and copying
what followed. It works well when answers repeat parts of the input (code edits, summaries).

### Bonus token
When the target checks k guesses, its forward pass also produces the distribution for the token *after*
the last guess. So a round where every guess is accepted yields **k + 1** tokens, and even a round where
the first guess is wrong still yields 1 (the target's own correction). Speculation never produces *fewer*
tokens per round than plain decoding; it can only cost more *time* per round.

### Residual distribution
With sampling, when the target rejects a guess d, the replacement is drawn from max(0, p − q),
renormalized: "what the target wants more than the draft offered". Together with accepting d with
probability min(1, p(d)/q(d)), this makes every output token follow p exactly (`ember/speculative/accept.py`, `verify`).

### Rollback
Verification writes K/V for every guess into the target's KV cache. Rejected guesses are undone simply by
setting the cache's `length` back to the last valid position. The stale entries get overwritten by the next
step, so nothing needs to be copied or erased. The draft's cache is rolled back the same way.

### Expected tokens per round
If each guess is accepted with probability α (given the ones before it were), one round with k guesses
yields on average 1 + α + α² + … + α^k = (1 − α^(k+1)) / (1 − α) tokens. At α = 0.9, k = 4 that is 4.1;
at α = 0.5 it is only 1.9, however large k is.

### Draft cost and fixed per-step costs
What makes speculation pay is how **cheap** a guess is compared with a target step. A model with ⅓ of the
parameters is *not* ⅓ of the time per step: every forward pass also pays for the vocabulary projection
(lm_head), Python and thread wake-ups. Our 0.5B draft costs ~0.45 of the 1.5B target per guess, which
caps the gain at ~1.3×. Published 2–3× speed-ups use drafts 10–50× smaller than the target.

### Adaptive speculation
Choosing k **each round** instead of fixing it: estimate α from recent rounds, measure how long draft
guesses and verify passes take on this machine, and pick the k (possibly 0 = don't guess) with the most
expected tokens per second. A **probe** (an occasional 1-guess round) notices when the text becomes
predictable again. For n-gram the probe is free: after a plain step, check whether its guess *would* have
matched.

### Benchmark conditions: thermal throttling, interleaving, best of N
A laptop CPU slows itself down when it is **on battery** (power saving) or **hot** (thermal throttling, here
above ~85 °C after a few minutes of full load), and other programs steal cores. So: plug in, close busy
apps, and **interleave** what you compare (run A, B, C, A, B, C, …, not A A A, B B B) so slowdowns hit
every option equally. Repeat and keep each option's **best** run (the least-disturbed one). Even then,
differences under ~10% are noise on this machine.

---

## Stage 7: Rust core

### Rust, Cargo, crate
**Rust** is a systems programming language: as fast as C/C++, but its compiler refuses many memory bugs
(use-after-free, data races) at compile time. **Cargo** is its build tool and package manager. A **crate**
is a Rust package (ours lives in `rust/`); crates from others (like `rayon`) are downloaded by Cargo.

### Release build
Rust (like C++) compiles slowly-but-checked code in *debug* mode and fully optimized code in *release* mode
(`--release`). Benchmarks only mean anything in release mode, where code can easily be 10–50× faster.

### FFI, bindings, PyO3, maturin
**FFI** ("foreign function interface") is how one language calls another. **PyO3** is the Rust library
for writing Python modules in Rust; **maturin** builds such a crate into a module Python can `import`.
This lets us swap one piece at a time from Python to Rust and compare the two directly.

### unsafe
Rust's escape hatch: a block where *you* promise the compiler that raw pointer access or CPU-specific
instructions are valid. Kernels use a small `unsafe` core wrapped in a safe function that checks sizes
first, so the rest of the program can't misuse it.

### Intrinsics, target features
**Intrinsics** are functions that map directly to single CPU instructions (like `_mm256_fmadd_ps` in our
C++ kernel). Rust has the same ones in `std::arch`. `#[target_feature(enable = "avx2,fma")]` tells the
compiler a function may use those instructions; we check at runtime that the CPU really has them.

### Thread pool, rayon, work stealing
A **thread pool** keeps worker threads alive and hands them tasks, avoiding the start-up cost each time.
**Rayon** is Rust's standard parallelism library. With **work stealing**, the work is cut into many small
pieces; a thread that runs out of work takes pieces from a busy thread's queue.

### Hybrid CPU, static vs dynamic scheduling
This laptop's CPU has 2 fast **P-cores** (performance, 4.6 GHz, each running 2 threads) and 8 slower
**E-cores** (efficiency, 3.4 GHz, simpler). **Static scheduling** (what OpenMP/PyTorch do by default) gives
every thread an equal share of the work up front, so everyone waits for the slowest core. That's why we
used only 2 threads so far. **Dynamic scheduling** (work stealing) lets fast cores simply do more pieces,
so slow cores can only help, not hold everyone back.

### Roofline: memory-bound vs compute-bound ceilings
Every kernel has two speed limits: how fast memory can deliver the bytes (~21 GB/s here) and how fast the
cores can do the arithmetic. The lower one is the **roofline** for that kernel. Decode is already at ~90%
of the memory limit, so no language can make it much faster. Prefill is far from it, limited by
arithmetic, which is where more cores and better instructions help.

### AVX-VNNI, W8A8
**AVX-VNNI** (`vpdpbusd`) multiplies 32 pairs of 8-bit integers and adds them into 32-bit sums in one
instruction: 4× the multiplies per instruction of float32 FMA, and no 16-bit overflow (which broke FBGEMM in
Step 13). Using it needs the *activations* in int8 too (**W8A8**): activations get scales chosen on the fly
("dynamic quantization"), one per group of 128 values of a row; one per whole row costs 7× more accuracy,
because a few "outlier" channels are much larger than the rest (Step 33a).

### Tiling / cache blocking
Splitting a big matmul into small tiles that fit in the CPU cache, so data is reused while it's still
close to the CPU instead of being fetched from RAM again. This is how BLAS libraries get their speed.

### Testing against the reference
The Python engine becomes the known-correct reference. Every Rust kernel must match it within a set
tolerance, just as Python was checked against Hugging Face in Step 5.

### Kernel fusion, handoffs between thread pools
Running several steps (norm, matmul, attention, ...) inside one kernel or one thread pool instead of one
library call each. Saves memory traffic, and avoids cores going idle between calls: idle cores drop their
clock speed and take time to ramp up again (Step 34b: 112 handoffs per forward cost ~0.6–1 s on battery).

### Discontinuous rounding (why W8A8 can't be compared bit for bit)
Rounding to int8 is a staircase: a value right at a step boundary jumps a whole step for a change in its last
bit. So two correct W8A8 implementations that add numbers in a different order give slightly different outputs,
and the right test is accuracy (perplexity, KL vs an exact version), not equality (Step 35).

### Batch invariance
Getting bit-identical output for a request whatever else is in the batch. Easy when every row is computed the
same way in the same order; lost as soon as different batch shapes take different code paths (here: Rust
layers alone, PyTorch in mixed batches, with W8A8 rounding magnifying the difference). Most serving engines
aren't batch invariant (Step 36).

### Grouped-query attention, data reuse in attention
With grouped-query attention, several query heads share one key/value head. Computing all of them together
reads each key and value once instead of once per query head (Step 35b): the same "reuse data while it's in
cache" idea as tiling.

---

## Stage 8: GGUF and 4-bit models

### GGUF
The single-file model format used by llama.cpp and Ollama. One file holds the configuration, the tokenizer
and the weights (usually already quantized). Layout: a small **header** (magic bytes `GGUF`, version, counts),
then **metadata** as key → value pairs (`qwen2.block_count = 28`, `tokenizer.ggml.tokens = [...]`), then one
**tensor info** per weight (name, shape, format, where its bytes start), then the raw tensor data, each
tensor starting at a multiple of the **alignment** (32 bytes by default).

### Binary parsing, little-endian
Reading a file as raw bytes: "the next 4 bytes are an unsigned 32-bit integer", "then 8 bytes of length,
then that many bytes of UTF-8 text". **Little-endian** = the lowest byte comes first (how x86 and ARM store
numbers), so the bytes `03 00 00 00` mean 3.

### Memory-mapped file (mmap)
Asking the OS to make a file *look like* memory: nothing is read up front; a page (4 KB) is loaded from disk
the first time it's touched, and the OS can drop it again under memory pressure. Lets a 4 GB model "load"
instantly, and the weights are shared between processes using the same file.

### 4-bit quantization, packing, nibbles
Storing each weight in **4 bits** (16 possible values) = ½ byte. Two weights are **packed** into one byte:
the low **nibble** (bits 0–3) and the high nibble (bits 4–7). Unpacking is two cheap instructions
(`and 0x0F`, `shift right 4`). Memory for a 7B model: float32 28 GB → int8 7 GB → 4-bit ~4 GB.

### Block quantization
Instead of one scale per row (our int8, Stage 3), one scale per small **block** of weights (32 in llama.cpp).
A big weight only spoils the precision of its own 32 neighbours. Essential at 4 bits, where there are only
16 levels to share.

### Quantization formats: Q8_0, Q4_0, Q4_K, Q6_K (k-quants)
llama.cpp's named formats. **Q8_0:** int8, one float16 scale per block of 32 (8.5 bits per weight).
**Q4_0:** 4-bit, one scale per 32 (4.5 bits). **K-quants** group 8 blocks of 32 into a **super-block** of 256:
one float16 scale for the super-block, and 6-bit scales for each block *relative* to it, so the per-block
scales cost little. **Q4_K** = 4.5 bits per weight with a scale *and* a minimum per block; **Q6_K** = 6.56
bits. A "**Q4_K_M**" file mixes them: most tensors Q4_K, the most sensitive ones (part of `ffn_down`/`attn_v`,
the output layer) Q6_K.

### Zero-point / asymmetric quantization
Instead of mapping zero to zero (symmetric: w = scale · q), also store a **minimum** (offset):
w = scale · q − min. The 16 levels then cover the actual range of a block (e.g. −0.1…+0.5) instead of a range
symmetric around zero (−0.5…+0.5), which wastes levels. Q4_K is asymmetric; Q4_0, Q8_0 and Q6_K are symmetric.

### AWQ (activation-aware weight quantization) rescaling
Before quantizing, multiply channel c of a norm by s_c and divide column c of the next matrix by s_c: the
model computes exactly the same thing, but the columns that meet large activations get "easier" to quantize.
Qwen's official GGUF files are made this way, so their weights can't be compared one by one with the original
model's (Step 39); only the model's output can.

### W4A8: integer dot products for 4-bit weights
Round the *input* row to int8 once per token (a scale per 32 values), then multiply it with the unpacked 4-bit
weights using integer instructions (`vpdpbusd`: 32 multiply-adds at once), applying the block scales once per
32 weights. Far less work than turning every weight into a float (Step 40b: 106 → 54 ms per token).

### Consistent rounding (letting errors cancel)
When an approximate result is computed as several terms (e.g. Σ(q−32)·x = Σq·x − 32·Σx), compute all of them
from the *same* rounded input, so their rounding errors cancel. Mixing a rounded term with an exact one sounds
more accurate but leaves an error proportional to the wrong thing (Step 40c: +1.3% perplexity vs +0.1%).

### Dequantize on the fly
The 4-bit weights stay packed in memory; the kernel unpacks each block into registers right before using it.
Decode speed is set by bytes read from RAM, so reading 4.5 bits instead of 8.5 per weight is the speed-up;
the extra unpacking arithmetic is nearly free because the CPU was waiting for memory anyway.

### Memory math for bigger models
Weights RAM ≈ parameters × bits ÷ 8. A 7B model at ~4.8 bits ≈ 4.4 GB, plus KV cache. Decode speed ≈
bandwidth ÷ weight bytes, so on this laptop (≈ 20 GB/s), about 4–5 tokens/s for a 4.4 GB model.

### Spin-waiting threads (OpenMP wait policy)
When a parallel loop ends, thread-pool workers don't go to sleep at once: they spin (busy-loop) for a while in
case more work comes, because waking a sleeping thread costs microseconds. Great when one library runs
back-to-back loops; harmful when two thread pools take turns (PyTorch's OpenMP and our Rust rayon pool), since
each pool's spinning threads occupy the cores the other one needs. Step 41: the 4-bit decode step through the
PyTorch path took 269 ms per token for this reason, versus 60 ms with whole layers in Rust (one handoff per
layer). `OMP_WAIT_POLICY=PASSIVE` makes OpenMP threads sleep at once: it helps the mixed case but slows
pure-OpenMP code, so the real fix is not mixing the pools in hot loops.

### Register tile / micro-kernel
The innermost piece of a matmul: a few input rows × a few weight rows (here 4 × 2) whose running sums all live in
CPU registers. Each loaded value is reused by every row of the other side: one weight load serves 4 inputs, one
input load serves 2 weights. Around it, cache blocking keeps the next-bigger pieces in L1/L2 (Step 42: 16 weight
rows unpacked once per task, inputs in blocks of 32 rows). Decode (1 input row) can't reuse anything, which is why
it has its own kernel.

### Scale granularity (how many values share one scale)
Smaller groups follow the data more closely (more accurate) but cost a float multiply-add each time the scale
changes. Step 42b measured it for 4-bit weights × int8 inputs: one input scale per 32 values → perplexity 13.698,
per 128 → 13.750 (+0.4%), per 256 (llama.cpp's Q8_K) → 13.844 (+1.1%). The coarser kernel was only 1.1–1.17×
faster on whole prompts, so we kept 32.

### Interleaved A/B benchmarking
On a laptop the clock speed follows the temperature, so two runs minutes apart can differ by 30% with identical
code. Fair comparison: one process switches between the two versions on alternate passes (A B B A ...) and
compares medians. Step 42b: separate runs gave contradictory answers; the interleaved run gave a clear one.

### CPU frequency scaling (HWP) and why "faster code" can run slower
The CPU picks its own clock speed many times a second (Intel HWP), guided by the OS's energy preference
(`balance_power` on battery, `balance_performance` on AC). It lowers the clock when cores are idle, and also when the
code mostly waits for memory (a higher clock wouldn't help it). Step 44: a leaner decode kernel looked *more*
memory-bound, so the CPU dropped to ~920 MHz and the whole step (attention, norms, Python) got slower, although the
kernel alone was faster. Measure the clock (`/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`) alongside the
speed; "tokens per second per GHz" separates code efficiency from clock effects.

### Spin-waiting worker pool
Workers that wait for the next job by busy-looping on a shared counter (with the CPU's `pause` hint) instead of
sleeping. A new job starts in well under a microsecond and the cores look busy, so the clock stays up. The cost is
power while waiting, so they sleep after a few ms without work. llama.cpp's threads work this way; ours do for decode
since Step 44 (`rust/src/spin.rs`).

### Oversubscription (more busy threads than free cores)
When the threads that want to run outnumber the free cores, the operating system takes turns: each thread runs
for a few milliseconds, then waits. A spin-waiting pool is hit hardest, because a job ends only when its *last*
task ends, and a worker that has been switched out holds everyone up while the others spin uselessly. Found
2026-12-16 (loose end L2): on a busy laptop (load average ~8 on 12 logical CPUs), the Rust decode path with its
default 10 threads ran at 10.8 tok/s; with 2–4 threads it ran at 21–23. On an idle machine all 10 cores help,
because work stealing gives the slow E-cores fewer tasks.

### Per-call overhead (crossing from Python to Rust)
Each call from Python into Rust converts its arguments (checking numpy arrays' types, shapes and borrows), releases and
re-takes Python's lock, and wakes the thread pool: microseconds each, but a decode step made 36 such calls with ~10
arguments each, ~5 ms per token. Handing the weights over once and making one call per token removed it (Step 44c).


### Multi-stage Docker build
A Dockerfile with two `FROM` steps. The first ("builder") image has the compilers and builds our Rust kernels into a
wheel; the second, final image starts clean and only copies that wheel in. Users download the small runtime, not the
~1 GB of compilers (Step 46).

### Target CPU: `native` vs a baseline like `x86-64-v3`
Compilers may only use instructions they're told exist. `target-cpu=native` means "everything this exact CPU has":
fastest here, but the program can crash with "illegal instruction" on an older or different CPU. A baseline such as
`x86-64-v3` (AVX2, FMA, BMI2: Intel Haswell 2013+, AMD 2015+) runs everywhere from that generation on. Code that needs
newer instructions (our AVX-VNNI kernels) is compiled separately with `#[target_feature]` and chosen at runtime after
asking the CPU what it supports (Step 46).

### Split GGUF files
A big model can be published as several GGUF files (`name-00001-of-00002.gguf`, `-00002-of-…`), made with llama.cpp's
`gguf-split`. Each part is a complete GGUF file with some of the tensors. Part 1 also has all the metadata, and every
part says which part it is (`split.no`, `split.count`). You open part 1; the reader finds and merges the rest
(Step 45).

## Stage 9: GPU foundations, and CPU prompt speed

### Cache hierarchy (L1 / L2 / L3) and working set
Between the cores and RAM sit small, fast memories: L1 (tens of KB per core, ~1 ns), L2 (here 1.25 MB per P-core, and
2 MB *shared* by each group of 4 E-cores), L3 (12 MB for the whole chip), then RAM (~100 ns away, ~20 GB/s). The data
a loop keeps reusing is its *working set*; if it fits in a cache level, reuse is fast. If not, every reuse goes to a
slower level ("thrashing").

### Cache blocking
Splitting a computation into pieces whose working set fits a cache level, finishing each piece before moving on. Step 47
suspected the prompt kernel needed it at 7B; measuring showed it didn't (no slowdown from 128 to 1024 input rows).

### Profiling / time breakdown
Measuring where time actually goes (which phase, which matrix) before changing code. Step 47: matmuls were 94% of a 7B
prompt, attention 4%, everything else 2%. Two guesses about caches turned out wrong; the measurements pointed at the
instruction mix instead.

### Instruction mix
What a kernel's inner loop spends its instructions on. Step 42's tile did 1 integer multiply-add instruction and 3 float
instructions per 32 weights × 1 input, so only a quarter of the work was the multiply itself. Counting instructions
per useful operation predicts speed well when a loop is compute-bound.

### Weight repacking / interleaving 8 rows (`Q4Kx8`)
Rearranging the weights once at load time into the order the kernel reads them. Here 8 weight rows are interleaved, so
one 256-bit register holds 4 values from each of 8 rows (one row per 32-bit lane). An input's 4 matching values are
*broadcast* (copied into every lane), so each lane computes a different output and the float work is shared by 8 rows.
llama.cpp does the same (`block_q4_Kx8`). Kept exactly as compact as the file (1152 bytes per 8 rows per 256 values), so
decode, which reads every byte once, is not slowed.

### Broadcast
Copying one value (here 4 bytes of input) into every lane of a vector register (`_mm256_set1_epi32`), so it can meet a
different weight row in each lane.

### F16C
x86 instructions that convert 8 half-precision floats to 8 single-precision floats at once (`vcvtph2ps`). They let the
repacked layout keep the file's 16-bit scales instead of storing them as 32-bit (smaller = faster decode).

### madvise(MADV_DONTNEED)
Telling the OS "I won't need these memory-mapped pages again". After repacking a tensor, its original file pages
leave the process's memory immediately, so RAM holds one copy. They would simply be re-read from the file if touched.


### Batched decode (many users at once)
When several users are generating at the same time, each is a *sequence*: its own conversation, KV cache and
position. A decode step for one user reads every weight once to make one token, limited by memory speed. Stacking all
users' rows into one matrix lets one read of the weights serve all of them, so total tokens per second can grow almost
with the number of users. Only the matmuls (and norms, SiLU) are shared; RoPE, the KV cache writes and attention stay
per user. Step 51 runs this all in Rust in one call (`forward_layers_batch`); before, 2+ users fell back to a slow
per-layer Python path.

### Bit-identical
Two results that are equal in every bit, not merely close. With floats this happens only when the same operations
run in the same order. Step 51: decode batches are bit-identical to running each user alone. A batch with a prompt
chunk is not, because more rows switch some matrices to another kernel that adds in a different order (a difference
of KL ~1e-4).

### Aliasing
Two names for the same memory, e.g. two numpy arrays made from one torch tensor. If code writes through both at once
(here: one KV cache passed as two users), the results are corrupted. Step 51's binding checks that no two caches'
memory ranges overlap.
### Paged KV cache: blocks, block table, pool
Instead of one tensor per request sized for its whole possible length, the KV cache is one big *pool* of
fixed-size *blocks* (here 16 positions, all layers). A request keeps a *block table*: the list of its blocks in
order. Position p is in block `table[p // 16]`, slot `p % 16`. Blocks are taken one at a time as a request grows and
given back when it ends. This is vLLM's PagedAttention, named after an operating system's virtual memory pages.
Here the pool is [blocks, layers, 16, kv_heads, head_dim] (Steps 52–53).

### Fragmentation
Free memory cut into pieces too small to use: e.g. 3 GB free in total, but no single 1 GB gap for a new request's
tensor. With equal-size blocks any free block fits any request, so there is none.

### Reference count and copy-on-write
A *reference count* says how many caches use a block; the block is free again when it drops to 0. Sharing lets two
requests with the same prompt start use the same blocks without copying. *Copy-on-write*: a shared block is copied
only at the moment someone needs to write into it, so the other users keep seeing the original.

### Block fingerprint (hash) and automatic prefix caching
A *fingerprint* is a short code computed from data (here blake2b, 128 bits) such that different data practically
never give the same code. Step 54 fingerprints each full KV block from its 16 tokens *and* the previous block's
fingerprint, so one code stands for every token from the start of the prompt to the end of that block. A new prompt
computes its blocks' fingerprints and looks them up: every hit is a block whose keys/values can be shared as they
are. vLLM calls this *automatic prefix caching*; SGLang gets the same effect with a *radix tree* of tokens.

### LRU (least recently used) eviction
When space runs out, throw away what was used longest ago first. Here: cached blocks that no running request uses
wait in an oldest-first list, and the pool takes the oldest back when it needs a block.

### Admission control and preemption
*Admission control* decides when a waiting request may start. Step 53 admits a request only if the pool can hold
every running request at its maximum length. *Preemption* (vLLM, not done here yet) admits more optimistically and,
if the pool fills, pauses a request and frees its blocks to recompute later.

## Serving models on a GPU

### Ember
The name of the engine: models that aren't in use sleep, keeping weights and conversations warm in
RAM, and wake fast, like embers relighting.

### TTFT (time to first token)
Time from sending a request until the first token of the reply arrives. It includes queueing, reading the prompt and,
for a sleeping model, waking it.

### VRAM (GPU memory)
The GPU's own memory: very fast (1–3 TB/s, ~50–150× this laptop's RAM) but small (16–80 GB). Weights and the KV cache
must be in it for the GPU to compute on them, so it is the scarce resource when serving several models or users.

### PCIe and pinned memory
PCIe is the link between the CPU's RAM and the GPU: ~25 GB/s in practice for PCIe 4.0 ×16, ~50 GB/s for 5.0.
Copying a 4.7 GB model therefore takes ~0.2 s. *Pinned* (page-locked) RAM is memory the OS promises never to move or
swap out, so the GPU can read it directly at full speed. Ordinary RAM must first be copied into a pinned staging
buffer, which makes the copy 2–3× slower.

### Sleep mode / wake
Moving an idle model's weights off the GPU into RAM (sleep) and back when it is needed (wake), while the server process
keeps running. vLLM's sleep mode is opt-in and drops the KV cache. In Ember it is on by default (the user can switch
it off) and keeps the used KV pages in CPU RAM while the model sleeps; each conversation's pages go back to the GPU only
when that conversation continues (KV-preserving sleep).

### Hot swap / model pool
One server holds several models; the GPU keeps the ones in use, and the rest wait in RAM, each moved in when a
request for it arrives and the least recently used moved out when memory is short.

### Pipelined wake
Copying a model to the GPU layer by layer and starting to compute on the first layers while later ones are still
copying, so copying and computing overlap instead of running one after the other.

### Paged KV cache (PagedAttention)
Storing the KV cache in small fixed-size pages (e.g. 16 tokens each) handed out as a conversation grows, instead of
reserving one block for the longest possible conversation per user. No memory is wasted on space that's never used,
and pages can be shared (prefix caching), moved, or copied individually (only used pages need to go to RAM on sleep).

### CUDA graphs
A GPU feature that records a sequence of kernel launches once and replays it with one call. A decode step launches
hundreds of small kernels; launching each separately costs a few microseconds of CPU time, which adds up to a large
share of a fast decode step.

How it is used (Step 57):
- **Capture:** run the decode step once inside `torch.cuda.graph(g)`. Nothing is computed for real; every launch is
  recorded, with the exact memory addresses it reads and writes.
- **Replay:** `g.replay()` launches the whole recording at once. Same kernels, same addresses, same sizes.
- **Static buffers:** because the addresses are baked in, the inputs (tokens, positions, block tables) must be written
  *into the same tensors* before every replay (`buf.copy_(new)`), and the outputs are read from the same tensors after.
- **Fixed shapes:** a graph is recorded for one batch size. Engines record a few sizes (1, 2, 4, 8, 16, ...) and pad
  a batch up to the next one; the padding rows do harmless work in a spare block.
- **No CPU waits inside:** anything that asks the GPU for a value (`.item()`, `.cpu()`, a Python `if` on a GPU
  number) cannot be recorded; it has to happen before or after the replay.

### Profiler: kernel time vs gaps
A profiler records every kernel the GPU runs, with its start and end time. Adding up the kernel times of one decode
step says how long the GPU was *working*; the step's wall time minus that sum is how long it sat *idle* (waiting for
the CPU to launch the next kernel, or between kernels inside a graph). Group the kernels by kind (matmuls, attention,
small element-wise ops) to see which kind to make faster. (Step 58; PyTorch's `torch.profiler`.)

### Achieved bandwidth
For a kernel that mainly reads memory (like a matrix-vector product reading a weight matrix once): bytes it must read
÷ its time. Compared with the GPU's peak (L4: 300 GB/s), it says how close the kernel is to the best possible: 90% is
very good, 60% leaves room.

### Matrix-vector product (GEMV)
A matmul where one side has a single row: one user's decode step multiplies one activation vector by each weight
matrix. Every weight is read once and used for only one multiply-add, so the speed is set by memory bandwidth, not by
arithmetic. Libraries tuned for big matmuls (GEMM) do not always reach full bandwidth on this shape.

### Kernel fusion on the GPU
Doing several small operations in one kernel instead of one kernel each. `rms_norm` written as PyTorch ops is ~7
kernels, each reading and writing the whole vector and each costing a few microseconds even inside a CUDA graph; one
fused kernel reads the vector once and writes it once.

### L2 cache (GPU)
A memory on the GPU chip shared by all SMs (L4: 48 MB), much faster than the main GPU memory. Data read recently may
still be there. A weight matrix smaller than 48 MB, timed alone in a loop, is read from L2 after the first time and
looks faster than memory allows (Step 58: "435 GB/s" on a 300 GB/s GPU). In a real decode step the 3 GB of weights
pass through once, so they come from memory. Fair timing cycles through copies that together exceed the L2.

### Autotuning
Trying several kernel settings (block sizes, number of warps, pipeline stages) on the real shapes and keeping the
fastest. Triton's `@triton.autotune` does it on the first call for each new shape and remembers the winner; the
timing flushes the L2 between runs. (Step 60.)

### Group-wise quantization: scale and minimum
Each row of a weight matrix is cut into groups of G consecutive weights (Step 61: G = 32). Each group gets its own
scale s and minimum m, so a group of small weights is not rounded as coarsely as a group of large ones. A weight is
stored as an integer q from 0 to 15 (4 bits) with w ≈ q·s + m; s = (max − min) / 15. Smaller groups: better quality,
more bytes for the scales (G = 32 with fp16 s and m: 4 + 32/32 = 5 bits per weight). In a dot product with x, a group
contributes s·Σ(q·x) + m·Σx, so the kernel never needs to rebuild the weights.

### Calibration data; activation-aware rounding
Some quantizers look at real inputs: a few thousand tokens of *calibration text* are run through the model and the
inputs of every matrix are measured. A weight that multiplies large inputs must be rounded more carefully: weighting
each column's rounding error by the mean square of its input (Step 62, "weighted search") cut Qwen2.5-1.5B's 4-bit
loss from +11.8% to +4.7% perplexity. The calibration text must never be the evaluation text.

### GPTQ (error feedback)
Quantizes a matrix one column at a time and moves each column's rounding error onto the columns not yet quantized,
in the way that cancels it best for the calibration inputs (it uses their x^T x and its inverse). Very good on inputs
like the calibration text; with too little or unrepresentative text it *overfits* (Step 62: worse than plain rounding
on held-out text).

### Tensor cores and tl.dot
Units in each SM that multiply small matrices (e.g. 16×16 by 16×16 in bf16) in one instruction, many times faster
than ordinary multiply-adds. Triton uses them through `tl.dot`. A matrix-vector product (one row) cannot use them
well; several users' rows, or a prompt's tokens, can (Step 63).

### Unpack once, then a library matmul
For many rows (a prompt, a big batch) a matmul is limited by arithmetic, not by reading the weights, and a 4-bit
kernel that unpacks each tile of weights for every tile of rows repeats that work many times. Unpacking the whole
matrix once into a bf16 *scratch buffer* (memory kept and reused, here one per matrix shape) and calling the library's
matmul (cuBLAS) costs one extra write and read of the matrix but runs the arithmetic at full speed. For few rows the
fused kernel wins (it reads only 4 bits per weight); engines switch between the two by the number of rows (Step 64b).
The size of the matrix matters too: if the unpacked copy fits in the L2 cache, it is written to and read back from
the cache, almost for free (Step 64c: from 32 rows for such matrices, from 256 for bigger ones).

### Tied embeddings
Some models use one matrix for both ends: the embedding (token id → vector, reading one row per token) and the output
layer, lm_head (vector → a score for every token, reading the whole matrix every step). Qwen2.5-1.5B and SmolLM2 do.
Quantizing the output layer then means keeping two copies: the embedding as it was, lm_head in 4 bits (Step 65).

### Quantized checkpoint file
Quantizing takes time (calibration and a search per group), so engines do it once and save the result: the packed
integers, scales and minimums, plus metadata saying how they were made (group size, method) and for which model.
Loading it skips both the work and the full-precision copy. GGUF files are one such format; ours is a safetensors file
next to the model (Step 66).

### Docker image
A packaged copy of a program with everything it needs (Python, libraries, compiled kernels). `docker run` starts it the
same way on any machine, which is how vLLM and most servers are deployed. Ember ships `ember:cpu` and `ember:cuda`.

### NVIDIA Container Toolkit and `--gpus`
Docker on its own can't see a GPU. The NVIDIA Container Toolkit, installed on the host, passes the host's GPU and its
driver into a container started with `docker run --gpus all`. The CUDA *libraries* travel inside the image (here,
inside the PyTorch wheel); only the *driver* comes from the host, so the host's driver must be new enough for the
image's CUDA version (12.6 needs driver 560 or newer).

### Wheel (pip package)
A pre-built Python package file. A wheel with the Rust parts already compiled means `pip install ember-llm` works
without installing Rust.

### CUDA, kernel, launch
CUDA is NVIDIA's platform for running code on its GPUs. A *kernel* is one function that runs on the GPU, executed by
thousands of threads at once, each on a different piece of the data (one output element, one row, ...). The CPU
*launches* a kernel: it sends the GPU a command saying which function to run on how many threads. A launch costs
roughly 5–10 µs of CPU time and does not wait for the kernel to finish. A decode step of a 28-layer model run op by op
in PyTorch is ~300–400 launches.

### SM, warp, thread block
A GPU is built from *streaming multiprocessors* (SMs): the L4 has 58, an A100 108, an H100 132. Each SM runs many
threads, in groups of 32 called *warps* that execute the same instruction at the same time on different data (like a
very wide SIMD register). A kernel's threads are split into *thread blocks*; each block runs on one SM and its
threads can share that SM's fast on-chip memory (*shared memory*).

### Host and device; synchronize
The *host* is the CPU with its RAM; the *device* is the GPU with its memory. Data must be copied from host to device
before the GPU can use it (over PCIe). Kernel launches are *asynchronous*: the host queues them and continues. So
to time GPU work, call `torch.cuda.synchronize()` (wait until the queue is empty) before reading the clock;
otherwise you measure only how fast the CPU queued the work.

### GPU memory bandwidth
How fast the GPU reads its own memory. The L4 has 24 GB of GDDR6 at ~300 GB/s, about 15× this laptop's RAM (~20
GB/s); an A100 has HBM at ~1.5–2 TB/s. Decode reads every weight once per step, so the same rule as on the CPU gives
the best possible speed: a 1.5B model in bf16 (3.1 GB) on an L4 can do at most ~300 / 3.1 ≈ 97 tokens/s for one user.

### bf16 and fp16
16-bit floating-point formats. fp16 has more digits (10-bit mantissa) but a small range (max ~65,504); bf16 keeps
float32's range (8-bit exponent) with fewer digits (7-bit mantissa). Models are trained in bf16, so it is the safe
choice. GPUs multiply 16-bit floats on special units (*tensor cores*) many times faster than float32, and the
weights take half the memory, so decode reads half the bytes.

### Launch-bound
A GPU program is launch-bound when the GPU finishes each small kernel faster than the CPU can launch the next one,
so it sits idle between kernels. Decode with one user is often launch-bound in plain PyTorch: hundreds of tiny
kernels per token. The fixes are fewer, bigger kernels (*fusion*) and *CUDA graphs* (record the launches once,
replay them with one call).

### Reference path
A simple, obviously-correct way to compute the same result as an optimized one, used to test it. On the CPU the
reference was PyTorch float32 (Stage 1) checked against Hugging Face; on the GPU it is the same Python model with
PyTorch's own CUDA kernels. Our own GPU kernels are then checked against it.

### Serverless GPU (Modal): image, volume, cold start
Modal runs a Python function in a container on a rented GPU only while the function runs, billed per second. The
*image* is the container's software (Python packages, our code), built once and cached. A *volume* is storage that
survives between runs (here: model files), billed per GB per month. A *cold start* is the delay to start a
container, load the image and the model before the first useful work.

### Triton: program, grid, block
Triton is a language (embedded in Python) for writing GPU kernels. Instead of writing what each of thousands of
threads does (CUDA), you write what one *program* does with whole blocks of data (`tl.load` a [16, 128] tile, multiply,
`tl.sum`), and Triton maps it onto threads. The *grid* is how many programs run, e.g. one per (user, KV head).
`tl.constexpr` sizes are fixed when the kernel is compiled and must be powers of two. `TRITON_INTERPRET=1` runs a
kernel on the CPU with numpy, slowly but exactly, which is how Step 56 was debugged without a GPU.

### Online softmax
Softmax needs the maximum score (for stability) and the sum of exponentials before any output can be computed,
which seems to need two passes over all scores. The online form keeps a running maximum m, running sum l and running
output o; when a new block of scores raises the maximum to m', the old l and o are rescaled by e^(m − m'). One pass,
and the scores are never stored. This is the core of FlashAttention and of decode-attention kernels.

### A prompt as rows (causal attention from per-row lengths)
A decode step has one new token per user; each is a *row* with its own position, its own KV slot to write and its
own length (how many positions it may see). A prompt chunk of T tokens is T such rows of one sequence: positions
start..start+T−1, lengths start+1..start+T, all sharing the sequence's block table. If every row's key and value are
written before attention runs, row i reads exactly positions 0..start+i, which is the causal mask, with no mask
built at all. So one kernel serves decode steps, prompt chunks, and batches mixing both (continuous batching), and
one CUDA graph per *row count* covers all of them (Step 67).

### Split-K / FlashDecoding
In decode, each user has one query, so a kernel with one program per (user, head) has few programs: with one user and
2 KV heads, 2 of the L4's 58 SMs do the attention. FlashDecoding splits each user's positions into slices handled by
separate programs, each producing a partial (m, l, o), and a second small kernel combines them with the online-softmax
rescaling. Worth it for long contexts.

### Tiled prompt attention (query tiles)
The decode kernel gives each new row (token) its own program, which reads the whole cache for itself: a 512-token
prompt reads the cache 512 times over. A query tile puts several consecutive rows of the same sequence (up to 8 here)
and all the query heads that share a KV head into one program. That program loads each K/V block once and does the
math for the whole tile as one small matrix multiply (`tl.dot`, which uses the tensor cores) instead of separate
vector products. Causality still comes from each row's own length: later rows in the tile simply see more positions.
Tiles never cross from one sequence into the next. The tile must be at least 16 queries tall for `tl.dot`, so small
head groups are padded.

### Time per output token (TPOT) and p95
TPOT is how long a user waits for each token after the first: (time of the last token − time of the first) / (tokens
− 1). It is what a user feels as reading speed; 100 ms per token is 10 tokens/s, faster than people read. With many
users at once, the average hides the unlucky ones, so serving benchmarks report the **p95**: the value 95% of users do
better than. The scoreboard's S3 counts total tokens/s only while each user's p95 TPOT stays under the limit.

### vLLM's 4-bit kernels (Marlin)
vLLM runs 4-bit checkpoints (AWQ, GPTQ) through Marlin, a hand-tuned CUDA kernel that keeps the 4-bit weights packed
in a layout made for the tensor cores and unpacks them in registers, so 4-bit weights stay fast with many users at
once. It is the yardstick for our own 4-bit kernels (Steps 61–66), which unpack with Triton and then use cuBLAS.

### Batched sampling on the GPU
Sampling picks each sequence's next token from its logits row (151,936 scores for Qwen). Done one sequence at a time on
the CPU, every row must first be copied from the GPU (600 KB each) and scanned alone: with 128 users that was most of
each step (Step 70). Batched, the penalties, temperature, top-k/top-p/min-p and the draw run as a few operations over
all rows at once where the logits already are, and only the chosen token ids (a few bytes each) go to the CPU. The
math per row is unchanged; only where and how many at a time.

### The GIL (one Python thread at a time)
CPython's Global Interpreter Lock lets only one thread run Python code at any moment; the others wait, and a waiting
thread gets its turn when the running one blocks (e.g. waits for the GPU or the network) or after a switch interval
(5 ms by default). Ember's server has two threads: one runs the engine's steps, the other the HTTP server. They don't
truly run in parallel, so HTTP work done *during* a step makes the step longer (Step 73). Handing work over in one
batch at the end of the step keeps it out of the step's way.

### cgroup CPU quota (containers)
Linux containers limit CPU with *cgroups*. A quota (`cpu.max`, e.g. "400000 100000" = 400 ms of CPU every 100 ms =
4 CPUs) caps how much CPU time the container gets, while the machine may still show all its cores. A program that
starts one thread per visible core then runs more threads than it has CPUs; they take turns, and work split evenly
between them waits for the slowest (oversubscription). Ember reads the quota and the CPU affinity (Step 74). Some
platforms (Modal) reserve CPUs without setting a quota.

### Choosing a kernel by timing it
When two ways to compute the same thing win at different sizes on different GPUs (our 4-bit kernel vs unpacking to
16 bits + cuBLAS, Step 72), a fixed threshold fits only the GPU it was measured on. Instead: time both on the real
input the first time a shape appears, keep the faster, and save the choice (like autotuning, which does the same
for a kernel's tile sizes). Time them as they will run: inside a CUDA graph, without Python's launch overhead.

### Triton specialisation (why new shapes compile)
Triton compiles a kernel the first time it is called with a new combination of compile-time constants
(`tl.constexpr`) and also of *kinds* of integer arguments: an integer equal to 1, a multiple of 16, or anything else
gets its own version (it can then use aligned memory loads). Compiling takes ~0.5–2 s. A server must run every kind
of shape it will meet before taking requests (its warm-up), or keep such integers fixed (Step 75: the block-table width
rounded up to a multiple of 16).

### Int-to-float by bit tricks
Turning a 4-bit integer q into a float normally takes a conversion instruction (`I2F`), which the GPU runs at a
fraction of the rate of a multiply-add. The trick (used by vLLM's Marlin): write q into the low bits of a float whose
exponent makes the last bit worth exactly 1. For float32, the bits `0x4B000000 | q` are the number 2²³ + q exactly;
subtract 2²³ and you have q, with an OR and a subtraction. For bf16, `0x4300 | q` is 128 + q; for fp16, `0x6400 | q`
is 1024 + q. Step 76 measured it: correct, but not where our 4-bit kernel's time went.

### Scale after the dot (per-group scaling)
A group-quantized weight is q·s + m. Instead of rebuilding every weight (one multiply-add per weight) and then
multiplying, one can multiply x by the raw integers q (exact in 16 bits) group by group and scale only the small
result: Σ x·(q·s + m) = s·Σ x·q + m·Σ x. Fewer operations per weight, but one scaling of the whole [rows × columns]
result per group, and many tiny products. Step 76: slower than rebuilding the weights, at every size.

### Split-K for matrix multiplies
A matmul's programs are usually one per tile of output columns. A matrix with few output columns and long rows
(Qwen's `w_down`: 1,536 columns, rows of 8,960) then has too few programs to keep every SM busy, each walking a long
row. Split-K cuts each row into S pieces done by S programs, each writing a partial sum; a small second step adds
the S pieces. More programs, a little extra traffic for the partial sums. (The same idea as FlashDecoding's split over
positions in attention.) Step 76: w_down at 16 rows in 4 bits 91 → 46 µs.

### A thin matmul (2–16 rows)
With a few users decoding, each matmul is a few rows of x times a big weight matrix: still limited by reading the
weights once, like the 1-row matrix-vector product, but libraries pick general matmul kernels for it that reach less
of the memory bandwidth. A kernel written for it pads the rows to the tensor cores' minimum (16) and streams the
weights once (Step 78's `gemm_small`).

### Shipping tuned settings per GPU
Autotuning picks each kernel's tile sizes by timing them on the GPU at hand; doing it for every shape at start-up can
take minutes. Since the best settings depend only on the GPU model (and roughly on the compiler version), they can be
measured once per GPU and shipped with the program; a machine with that GPU starts with them, and one with another
GPU tunes as before. vLLM ships such tables for its fused-MoE kernels. Ember: `ember/autotune_defaults.json`
(Step 77).

### Async scheduling (overlapping the host and the GPU)
A serving loop that waits for each step's sampled tokens on the host before it prepares the next step leaves the GPU
idle while the host works (Ember at 8 users: ~2.4 ms per 13 ms step, Step 78). With async scheduling the sampled
tokens stay on the GPU and are copied straight into the next step's inputs, so the next step starts at once, while
the host turns the previous step's tokens into text and streams them. Stop checks then lag by one step. vLLM does
this by default.

### A control in an experiment
A **control** is the same measurement on something you did not change, to tell your own effect from the setup's.
Step 80a: Ember's second 128-user run was ~15% slower than its first. Running vLLM the same way showed vLLM slowed
down just as much, so the cause had to be shared: the test client, not the engine. Without the control it would have
looked like an Ember bug.

### HTTP keep-alive and connection pools
Opening a TCP connection costs a round trip, so HTTP clients keep connections open ("keep-alive") and reuse them from
a pool. A server closes idle ones after a few seconds (uvicorn: 5 s). Two things to know when benchmarking:
- a request on a connection the server is closing at that moment fails (`ReadError`, Step 79b);
- how a client hands out pooled connections can itself serialise requests. Step 80a: an httpx client reusing 128
  connections sent 128 requests over 2.3 s instead of 0.35 s.

A load test must not measure its own client. One way to make sure is a new client per run.

### CUDA streams and events
A **stream** is a queue of GPU work that runs in order, while the CPU (host) goes on. An **event** is a marker put
in the queue; the host can ask whether the GPU has reached it, or wait for it. A copy to *pinned* (page-locked) host
memory can be queued too (`non_blocking=True`). Async scheduling (Step 80b) queues step k+1 behind step k and
waits only on the event after step k's token copy.

A trap: `torch.tensor(values, device="cuda")` copies with a synchronisation that waits for everything already
queued. A few such small tensors in the sampler would quietly turn async scheduling back into sync. They go through
pinned memory with `non_blocking=True` instead (`batch_sampler._dev`).

### Pre-shuffled weight layouts (Marlin, tinygemm)
Tensor cores read their operands in a fixed per-thread order ("fragments"). A kernel that loads weights in their
natural row order has to shuffle them in registers or shared memory on every call. Marlin and PyTorch's tinygemm
(`_convert_weight_to_int4pack`) shuffle the packed 4-bit weights into that order *once*, when the model loads. Each
call then loads wide contiguous chunks and turns nibbles into half floats with a few bit operations, in place. The
file format stays the same; only the in-memory copy changes.

### Synthetic vs real workloads
A synthetic benchmark (S1–S3: random text, fixed 128-token prompts) isolates one thing: the decode step, or prompt
speed. Real use looks different:
- a code assistant sends long prompts (several files, thousands of tokens);
- many requests share most of that prompt (the same repository), so the prefix cache matters;
- attention over long contexts costs more per token.

The code test (Step 80d, called "S4 code" there; renamed in Step 81) is a workload like that: Ember's own source files as context, several users per repository, a
different question each.

### Pageable vs pinned memory, and hidden syncs

- **Pageable memory** is ordinary host memory that the OS may move. The GPU cannot copy from it directly, so a copy
  from it goes through a staging buffer, and the call returns only when the copy is done. On a busy stream that means
  waiting for **all work queued before it**.
- **Pinned (page-locked) memory** stays put, so the GPU can copy from it on its own. `x.pin_memory().to("cuda",
  non_blocking=True)` queues the copy and returns at once.
- **Hidden syncs:** innocent-looking lines like `mask[rows, cols] = True` (the Python `True` becomes a CPU tensor
  copied from pageable memory), `.item()`, `.tolist()`, or `torch.tensor(x, device="cuda")`.
- **Finding them:** `torch.cuda.set_sync_debug_mode("warn")` warns at every synchronising call. Ember turns it on
  after warm-up with `EMBER_SYNC_DEBUG=1` and prints each distinct call stack once.

### Tensor core instructions by hand: mma.sync, ldmatrix, cp.async
Triton writes these for you; a CUDA kernel can use them directly (inline PTX), which is how Marlin works:
- **`mma.sync.m16n8k16`**: one warp (32 threads) multiplies a 16×16 tile of A by a 16×8 tile of B and adds into a
  16×8 tile of C, in bf16 or fp16 with float32 sums. No thread holds a whole tile: each holds a fixed piece of it
  (a *fragment*), e.g. for B thread t holds the 4 values at column t/4, rows 2·(t%4), +1, +8, +9. The PTX manual
  gives the map; a layout bug gives wrong numbers, not an error.
- **`ldmatrix`**: loads 8×8 tiles from shared memory straight into that fragment order, one row address per thread.
- **`cp.async`**: copies global memory to shared memory without passing through registers, and without waiting.
  The kernel starts the copy for chunk c+2 and computes chunk c meanwhile (a *pipeline* of 2–4 *stages*);
  `cp.async.wait_group` waits only for the oldest chunk.
- **Pre-shuffled + in-register unpacking:** if the 4-bit weights are stored in fragment order, each thread loads its
  own 16 bytes with one wide load and turns them into B fragments with a few bit operations
  (`(w >> 4i) & 0x000F000F | 0x43004300` is two bf16 values 128 + q).

### TPOT vs inter-token latency (ITL), and mean / p50 / p95
- **TPOT** (time per output token) is one number per request: (time of last token − time of first token) /
  (tokens − 1). **ITL** is every single gap between two consecutive tokens of a request.
- **mean / p50 / p95:** the average, the middle value, and the value 95% of the samples are under. If a server is
  slower only in its tail, its p95 is far off but its p50 is not; if mean, p50 and p95 are all off by the same amount,
  the cost is paid on every round. A histogram of all ITL gaps shows which one it is at a glance (Step 86c).

### Timing on the GPU's own clock (CUDA event timing)
A CUDA event put into the GPU's queue gets the GPU's timestamp when the GPU reaches it. Two events around some work
give the GPU's own time for it; an event at the end of one step and one at the start of the next give the time the
GPU sat **idle** in between. Read them later (after a sync that happens anyway), and the measuring costs nothing.
Zero idle means the host keeps the GPU fed and only GPU work can shorten the step (Step 86c).

### Repetition penalty
Lowers the score of every token the request has already seen (positive scores divided by the penalty, negative ones
multiplied), so the model repeats itself less. Many models ship a default in `generation_config.json` (Qwen2.5: 1.1),
and servers apply it unless the request overrides it. On a GPU it touches the whole [users × vocabulary] logits table
every step, so how it is written matters: 6 separate PyTorch operations took 4.15 ms at 128 users; one kernel that
reads each value once, 0.75 ms (Step 86c).

### FlashAttention-2's tricks for the prompt kernel
- **Packed query slots:** a program multiplies M query vectors by each key tile. If the query heads per KV head (6
  in Qwen2.5-1.5B) are padded to a power of two (8), a quarter of every product is padding; packing (row, head) pairs
  densely fills 126 of 128 slots.
- **Unmasked tiles below the diagonal:** in causal attention, key tiles before a tile's first query position are seen
  whole by every query of the tile: no causal or bounds mask is needed. Only the tiles on the diagonal are masked.
- **exp2:** `exp(x) = exp2(x · log2 e)`. Folding log2 e into the score scale lets the softmax use the GPU's native
  base-2 exponential; the base cancels in the final division by the running sum.
Together: Ember's prompt kernel went from ~31 to ~49 TFLOPS on the L4 (Step 87).

### Python's GIL and work that "lets go" of it
Only one Python thread runs Python code at a time: it holds the **GIL** (global interpreter lock). Libraries written
in C or Rust can let go of it while they work, so other Python threads run meanwhile; some don't. Hugging Face's
tokenizer: `encode` keeps the GIL, `encode_batch` lets go. In a server, the HTTP thread tokenizing a long prompt
with `encode` also slows the engine's thread, which needs the GIL to launch its GPU kernels. Measuring it: spin a
counter in a second thread and see how fast it counts while the first works (Step 88: 45% under `encode`, 93% under
`encode_batch`).

### Group sums in a 4-bit matmul
With weights stored per group of 32 as `scale · q + min`, a dot product is `scale · Σ q·x + min · Σ x` per group. The
second part needs `Σ x` for every 32-value group of the input row (`xsum`), computed once per matmul call and shared
by all output columns. Tiny, but 113 calls per decode step: a generic reduce kernel at 4-16 µs each cost ~1 ms per
step, a dedicated one at 1-2 µs ~0.2 ms (Step 88).

### Timing small kernels where they run
A kernel of a few microseconds, called from Python in a loop, is timed by its launch (the host's work to start it),
not by its GPU work: Triton's launcher made a 1.3 µs kernel look like 32 µs. Inside a CUDA graph (as Ember serves),
launches cost almost nothing. Record many calls into one graph and time the replay (Step 88).

### Folding the scale into 4-bit weights, warp tiling, double buffering
- **Folding:** a 4-bit weight is `scale · q + min`. Either multiply the raw `q` and fix up each group's partial sum
  afterwards (an extra float32 pass and a second set of accumulators), or rebuild the real bf16 weight in registers
  first and let the tensor cores accumulate straight into the result (Marlin's way). Step 89: the second is faster
  at 32-1,024 rows.
- **Warp tiling:** a block's output tile can be split among its warps by columns only, or by rows and columns; the
  second gives each warp a squarer piece, so what it loads is reused by more multiplies.
- **Double buffering in registers:** load the next step's inputs before computing on this step's, so the load's
  latency hides behind the arithmetic. With `asm volatile` instructions the compiler won't reorder them for you.

## Stage 10: Sleep, wake, and several models on one GPU

### Same address, different memory (GPU virtual memory)
Like a CPU, a GPU uses *virtual* addresses: numbers that the driver maps to real memory. CUDA lets a program reserve a
range of addresses on its own, put memory behind it (map), take the memory away (unmap) and later map other memory at the
same addresses. For a sleeping model this is the key trick: its memory goes to someone else, its addresses stay, and
everything that remembers those addresses (CUDA graphs above all) still works after waking.

### Pinning cost
Pinned RAM copies at full speed, but making it pinned is slow (the operating system locks every page). So a server pins
its buffers once, and reuses them for every sleep, instead of pinning at the moment a model must leave.

### Resident memory of a sleeping model
What stays on the GPU after weights and KV cache have left: recorded graphs, their work buffers, compiled kernels, small
tables. It limits how many sleeping models one GPU can carry.

### KV tiers: spill and restore
Cached conversations can live in two places: GPU memory (fast, small) and pinned RAM (larger, 12 GB/s away on our L4).
**Spill** copies a block to RAM when the GPU must let it go; **restore** copies it back when a prompt needs it. It pays
because copying is far cheaper than reading again: an 8,000-token chat is 219 MB, 23 ms to copy, ~570 ms to recompute.

### Least recently used, turns and fair shares (several models)
Three rules for one GPU and many models. **Least recently used:** when room is needed, the idle model nobody asked for longest leaves
first. **Turns:** if the others are busy, each holds the GPU for a while (2 s), its unfinished replies paused in between. **Fair share:** of
the models that do fit together, the one that has used the least GPU time takes the next step.

### Keep-alive and wake on arrival
*Keep-alive* (`--sleep-after`, 300 s) is how long a model may be idle before it leaves the GPU. *Wake on arrival* starts bringing it back when
the request comes in, while its text is still being turned into tokens.

### Deep sleep
A sleeping model whose weights and conversations are in a file, not in RAM. Its process, compiled kernels and addresses stay. Used when
RAM runs short; waking is then as fast as the disk, or almost as fast as from RAM if Linux still has the file in its page cache.

### Page cache, file pages and anonymous memory
The *page cache* is RAM Linux fills with files it has read; it takes that RAM back whenever a program needs it. *Anonymous* memory is what
a program writes itself: it can only leave RAM through swap. Mapping weights from a file turns the second kind into the first.

### Memory pressure and a RAM reserve
When little RAM is left, Linux swaps or ends the largest process. Ember keeps a reserve (a tenth of the RAM): below it, sleeping models go
into deep sleep, one at a time.

### Rounding up to a power of two (pinned memory)
PyTorch rounds each pinned block up to the next power of two and keeps it when it is freed. Good for small buffers that come and go;
for one block of 14.2 GB it means 16. Ember asks CUDA for its big blocks itself, at their exact size (Step 97).

### Router
A program in front of several servers that passes each request to the right one. vLLM needs one to share a GPU between models, since each of
its processes serves one model.

### Poisson arrivals
Requests that come at random moments with a fixed average rate, as from many independent users. Fairer than a steady beat: some
moments are crowded, others empty.

### Virtual addresses that are never given back
A range of GPU addresses set aside with `cuMemAddressReserve` costs no memory but stays taken until `cuMemAddressFree`. A program that
loads and unloads models for weeks should give them back (Step 99).

## Stage 11: Mixture of experts and gpt-oss

### Mixture of experts (MoE)
Instead of one MLP a layer has many small ones, the *experts*, and each token uses only a few. The model can store much (all experts) and
still read little per token. gpt-oss-20b has 32 experts per layer and uses 4: of 21B weights a token reads about 3.6B.

### Router
Here: the small matrix in an MoE layer that gives each token one score per expert. The best k are used, their outputs added with the
softmax of the scores as weights. (Not the *router* in front of several servers, Stage 10.)

### Grouping by expert, ragged matmul
In a batch each token wants other experts. Sorting the tokens by expert means each expert's weights are read once per step for all its tokens. The
groups have different sizes ("ragged"), so the work is cut into tiles: (expert, first row, rows). How many tiles there can be at most
depends only on the number of tokens, so a GPU program can start that many and let the empty ones stop at once: the CPU
never has to know which experts were chosen, and the step can be a CUDA graph.

### MXFP4
4-bit floating point: sign, two exponent bits, one bit of fraction, so 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the negatives. 32 weights share one
byte that holds a power of two. 4.25 bits per weight. The steps between values are small near 0 and large far away, like the weights themselves.

### Sliding-window attention
A token sees only the last W positions (128 in every second layer of gpt-oss). The layers between see everything, so far information still arrives.

### Attention sink
One more score per head in the softmax that belongs to no token. A head with nothing to say gives it the weight and adds almost
nothing, instead of having to look at some token.

### YaRN
Stretches rotary positions for longer texts: pairs that turn slowly (long distances) are slowed down by the full factor, fast ones (neighbours)
not at all, those between partly. q and k become a little longer too, so that attention stays sharp.

### Harmony, channels
gpt-oss's chat format. A reply consists of messages in channels: `analysis` is the model thinking, `final` the answer. The server sends the
answer as `content` and the thinking as `reasoning_content`; the thinking is left out of the next turn's prompt.

### Compiling GPU kernels without a GPU
A compiler needs to know the GPU's type, not have one. `gpu/compile_check.py` compiles Ember's newer Triton kernels for an L4 on any
machine: mistakes and too much shared memory show up for free.

### Step 106: why a kernel is slow when the multiplication is not

- **The floor first:** count the multiplications and divide by what the card can do. gpt-oss's experts need 1.7 ms per layer for 1,024 tokens; Ember took 9.9. So the time was in what surrounds the multiplication.
- **Blocks decide how often inputs are read:** a program that computes 64 output columns reads its rows of x whole. Twice as wide a block, half as many readings.
- **A power limit moves the bottleneck:** an L4 may draw 72 W. At that limit the clock falls. A part that did little work was a rest for the card; without it, the other parts run at a lower clock. Compare whole steps, not parts.
- **Warm and cold weights:** a benchmark that repeats one layer finds its weights in the cache. A real step never does. Measure all layers in turn.

### EAGLE-3 head
A drafter that is not a model of its own but a small layer on top of the big one. The big model has just computed hidden states for the last token, which hold much of what it "is about to say". The head
reads them (from three depths) and guesses the next tokens. So it can be far smaller than a draft model and still guess well, but it is trained for exactly one big model.

### P-EAGLE
An EAGLE head that gives all its guesses in one pass. Placeholder tokens stand where the unknown earlier guesses would be. The usual head needs one pass per guess, because each guess is the input of the next.

### Acceptance length
Average tokens per round of guessing and checking, the big model's own token included. 1 means no guess was ever right. Speed-up = acceptance length x time of a plain step / time of a round.

### Why guesses cost more with a mixture of experts
In a dense model all tokens use the same weights, so checking 8 costs about as much as computing 1. With experts each token may choose others, and their weights must be read too. gpt-oss-20b: 15.8 ms for one row, 27.9 for eight.

## Models with a running state: Qwen3.5 to 3.8

### Running state (linear attention)
Ordinary attention keeps a key and a value for every token and looks at all of them for each new one. The *gated linear attention* in three of four layers of Qwen3.5 to 3.8 keeps one matrix per head instead. Each token changes it: old content fades a little, new content is
written in. Memory and work per token stay the same however long the text is. The price: the past is mixed into one matrix, so it cannot be cut back to an earlier token.

### Hybrid model
A model with both kinds of layers. In Qwen3.5, every fourth layer has ordinary attention, which finds exact places in the text; the others are cheap and carry the general sense.

### Saved state
A copy of the running states at one place in the text. A new request can start only from such a place, so what matters is *where* the copies are made: after the instructions, after the person's last message, before a reply and at its end. That is where an agent's next prompt goes on.

### Solving a chunk at once
Each token's change depends on the changes before it, which would mean one token after the other. Within a chunk of 64 tokens these dependencies are a triangular system of equations, which a GPU solves in one call, for all chunks together. Only the state is handed from chunk to chunk.
