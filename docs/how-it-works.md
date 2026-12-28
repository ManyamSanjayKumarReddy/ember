# How it works

Ember is about 16,000 lines: Python for the logic, Rust and C++ for the CPU's kernels, CUDA C++ and Triton for the GPU's. PyTorch brings the
tensors and the remaining matrix multiplies. Comments such as "Step 82" are the numbers of the development log; each step was a prediction,
a change and a measurement. [concepts.md](concepts.md) explains every term from the basics.

## The path of a request

1. **`server/app.py`** takes the HTTP request, puts the messages into the model's chat template and turns the text into tokens.
2. **One worker thread** owns the models. `hosting/pool.py` decides which model is on the GPU, `engine/engine.py` which requests are in the next step.
3. **A step** (`Engine.step`) is one pass through the model for everybody: one new token for each running reply, and a piece of the prompts that just arrived
   (*continuous batching*). New requests join at the next step; nobody waits for a batch to end.
4. **The KV cache** (`kv/blocks.py`, `kv/prefix_cache.py`) keeps what the model computed for earlier tokens, in blocks of 16 tokens. A prompt that starts like an earlier one,
   such as the next turn of a chat, takes those blocks and computes only the rest.
5. **On the GPU** a step for a given number of rows is recorded once as a *CUDA graph* and then replayed with one call. That is why the Python around it costs little.
6. **The sampler** picks the tokens, for all users at once; the text goes back as a stream.

## What makes it fast

- **4-bit weights** (`gpu/q4.py`, `kernels/q4_marlin.cu`): the weights lie in the order the GPU's tensor cores read them, so they are unpacked in registers and never in memory.
- **CPU prompts in 8-bit integers** (`rust/src/w8a8.rs`): VNNI instructions multiply 32 small numbers at once. Whole layers run in Rust in one thread pool.
- **Speculative decoding** (`speculative/`): something cheap guesses the next tokens and the model checks all of them in one step. By default the guesses are
  copied from the text itself, which needs no second model and helps when code or a document is repeated. A smaller model or an EAGLE-3 head guesses better (`--draft`). The engine measures whether guessing pays and stops when it does not.
- **Steps ahead**: the next step is started before the last one's tokens are on the CPU.

## Sleeping models

Recorded CUDA graphs hold addresses. A model that leaves the GPU therefore keeps its *addresses* and gives back only the memory behind them (`gpu/memory.py`); on waking, new memory is put
behind the same addresses, the weights are copied back in the order the layers need them, and the first step starts while the last layers are still on their way (`hosting/sleep.py`).

## How we know that it is right

- The scores (logits) are compared with Hugging Face `transformers`; GGUF files with llama.cpp's own reader, bit for bit.
- Every fast path is compared with a slow, plain one: batched against alone, speculative against normal, after a sleep against before.
- `python -m pytest tests/engine/test_batching.py`, one file at a time: some files switch Triton into its interpreter, which does not go together with others in one process. Many tests need a small model in `models/`.
  The GPU tests take `DEVICE=cuda`.

## The folders

Everything is in `ember/`, one folder per job. `tests/` has the same folders.

| Folder | Its job | Start reading at |
|---|---|---|
| `server/` | HTTP: the API, the chat page, keys and limits, the report of each request | `app.py`, then `scheduler.py` (the worker thread) |
| `engine/` | which requests are in the next step, and which token comes next | `engine.py`: `step()` moves everybody forward by one |
| `model/` | the transformer, the tokenizer, mixture of experts, recorded steps | `transformer.py` |
| `kv/` | what the model remembers of each conversation | `blocks.py`, then `prefix_cache.py` |
| `speculative/` | guessing tokens and checking them | `accept.py`: the rule that keeps the text the same |
| `hosting/` | models that sleep, wake and take turns on one GPU | `lifecycle.py`, then `pool.py` |
| `loading/` | from a model's name to its files, its format and its device | `hub.py`, `choose.py` |
| `quant/` | weights in 8 and 4 bits | `linear.py`, `quantize4.py` |
| `gpu/` | kernels in Triton, memory, and the choices timed for each GPU | `attention.py`, `q4.py` |
| `kernels/` | kernels in C++ and CUDA, and how they are compiled | `int8_linear.cpp`, `q4_marlin.cu` |
| `cli/` | the `ember` command | `main.py` |

`ember/settings.py` is the one table behind flags, the YAML file and the environment.

The CPU's fast path is in Rust, in `rust/src/`: `layer.rs` (a whole transformer layer), `w8a8.rs` (prompts in 8-bit integers), `kquants.rs` and `x8.rs` (4 bits), `spin.rs` (the thread pool).
