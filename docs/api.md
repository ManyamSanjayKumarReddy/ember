# API

`ember serve` speaks OpenAI's HTTP API at `http://localhost:8000/v1`.

| | |
|---|---|
| `POST /v1/chat/completions` | chat, with or without `stream` |
| `POST /v1/completions` | plain text to continue |
| `GET /v1/models` | the models here: state, memory, last use |
| `POST /v1/models/{name}/sleep`, `/wake`, `/unload`, `/sleep_after` | [sleep](#sleep-and-wake) |
| `GET /health` | `ok`, for load balancers |
| `GET /metrics` | numbers for Prometheus |
| `GET /` | the chat page |

**Fields it knows:** `model`, `messages` (text; not images), `prompt`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `stop`, `seed`, `stream`, `stream_options.include_usage`; and `top_k`, `min_p`,
`repetition_penalty`, `ignore_eos`, `continue_final_message` as vLLM has them. **Not there yet:** tools, structured output, `n` above 1, `logprobs`, pictures: a request with one of these gets status 400 and the reason. Embeddings are missing too. Other fields are ignored.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
stream = client.chat.completions.create(model="Qwen/Qwen2.5-0.5B-Instruct", stream=True,
                                        messages=[{"role": "user", "content": "Write a haiku about CPUs"}])
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- `max_tokens`: 512 when it is missing; -1 means until the model ends, as far as there is room (at most a quarter of `--kv-cache-mb` for one reply).
- `continue_final_message: true`: the last message is a reply that was cut, and the model goes on where it ends. Not for gpt-oss.
- A prompt longer than `--max-seq` gets status 400 with the code `context_length_exceeded`.
- With one model, any `model` name will do; with several it chooses one.
- gpt-oss thinks before it answers. The thinking comes in `reasoning_content`, beside `content`.
- `usage.prompt_tokens_details.cached_tokens`: how much of the prompt did not have to be read again.
- A client that hangs up stops its reply.

## Keys

Without keys everybody who reaches the port is let in. By default that is only your own machine. Before you use `--host 0.0.0.0`, set keys:

```bash
export EMBER_API_KEY=$(openssl rand -hex 24)
ember serve Qwen/Qwen2.5-1.5B-Instruct --host 0.0.0.0
```

For several people, a file with one line per key, `ember serve ... --api-keys-file keys.txt`:

```
# name   key                 limits and rights (all optional)
alice    sk-alice-0123456789  requests-per-minute=60  requests-at-once=4
ops      sk-ops-0123456789    admin
```

- The client sends `Authorization: Bearer KEY`, as all OpenAI clients do.
- A wrong key gets 401, a key over its limit 429 with `Retry-After`. Errors look like OpenAI's: `{"error": {"message": ..., "type": ..., "code": ...}}`.
- Sleep, wake and unload need a key marked `admin`. Keys from `EMBER_API_KEY` are admin keys. `/metrics` needs a key; `/health` and the chat page do not.
- Ember speaks HTTP. On the open internet, put a proxy with HTTPS in front of it.

## Sleep and wake

After 300 seconds without requests a model leaves the GPU for RAM, its conversations with it; the next request wakes it (a 7B in 4 bits: half a second to the first token). On a CPU it leaves RAM for a file.

```bash
M=http://localhost:8000/v1/models/Qwen/Qwen2.5-1.5B-Instruct
curl -X POST $M/sleep            # ?deep=true: out of RAM too, into a file
curl -X POST $M/wake
curl -X POST $M/unload           # give all its memory back; the next request loads it again
curl -X POST $M/sleep_after -H "Content-Type: application/json" -d '{"seconds": 60}'     # null: never
```

The settings are `sleep-after`, `ram-reserve-mb` and `EMBER_SLEEP_DIR` (where the files go; default `~/.cache/ember`).
