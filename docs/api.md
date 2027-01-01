# API

`ember serve` speaks OpenAI's HTTP API at `http://localhost:8000/v1`.

| Endpoint | What it does |
|---|---|
| `POST /v1/chat/completions` | chat, with or without `stream` |
| `POST /v1/completions` | plain text to continue |
| `GET /v1/models` | the models here: state, memory, last use |
| `POST /v1/models/{name}/sleep`, `/wake`, `/unload`, `/sleep_after` | [sleep](#sleep-and-wake) |
| `GET /health` | `ok`, for load balancers |
| `GET /v1/requests` | the last 64 requests of your key: [where their time went](#why-was-this-slow) |
| `GET /metrics` | numbers for Prometheus |
| `GET /` | the chat page |

**If Ember has a key,** every one of these needs it, except `/health` and the chat page:

```bash
curl http://localhost:8000/v1/requests -H "Authorization: Bearer $EMBER_API_KEY"
```

Put your key in place of `$EMBER_API_KEY`, or set it in the terminal where you type this. In Python, give it to the client: `api_key="YOUR_KEY"`. How to make one: [keys](#keys).

## Send a message

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
stream = client.chat.completions.create(model="Qwen/Qwen2.5-0.5B-Instruct", stream=True,
                                        messages=[{"role": "user", "content": "Write a haiku about CPUs"}])
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Fields

| For | Fields |
|---|---|
| the text | `model`, `messages` (text; not images), `prompt` |
| the length | `max_tokens` or `max_completion_tokens`, `stop`, `ignore_eos` |
| chance | `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed` |
| streaming | `stream`, `stream_options.include_usage` |
| tools | `tools`, `tool_choice` (`auto` or `none`) |
| the chat's form | `continue_final_message`, `chat_template_kwargs` (for Qwen3: `{"enable_thinking": false}`) |

**Not there yet:** structured output, `tool_choice: "required"`, `n` above 1, `logprobs` and pictures. A request with one of these gets status 400 and the reason. Embeddings are missing too. Other fields are ignored.

**Good to know**

- `max_tokens`: 512 when it is missing (with `tools`: no limit); -1 means until the model ends, as far as there is room (at most a quarter of `--kv-cache-mb` for one reply). Long replies share the memory: if it runs out, the request that came last pauses and goes on later, with the same text (`usage.ember.stepped_back`).
- `continue_final_message: true`: the last message is a reply that was cut, and the model goes on where it ends. Not for gpt-oss.
- A prompt longer than `--max-seq` gets status 400 with the code `context_length_exceeded`.
- With one model, any `model` name will do; with several it chooses one.
- gpt-oss and Qwen3 think before they answer. The thinking comes in `reasoning_content`, beside `content`.
- `usage.prompt_tokens_details.cached_tokens`: how much of the prompt did not have to be read again.
- A client that hangs up stops its reply.

## Tool calling

With **Qwen2.5**, **Qwen3**, **Qwen3.5 to 3.8** and **gpt-oss**. Send `tools` as to OpenAI; a call comes back in `tool_calls`, with `finish_reason: "tool_calls"`. Run the function and send the result as a message with `role: "tool"`.

```python
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather in a city now",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "What is the weather in Paris?"}]
reply = client.chat.completions.create(model="Qwen/Qwen3-8B", messages=messages, tools=tools).choices[0].message
call = reply.tool_calls[0]                    # .function.name, .function.arguments (JSON)
messages += [reply, {"role": "tool", "tool_call_id": call.id, "content": "17 degrees, rain"}]
print(client.chat.completions.create(model="Qwen/Qwen3-8B", messages=messages, tools=tools).choices[0].message.content)
```

- **Nothing gets lost.** Models sometimes write a call that is not valid. Then `content` has exactly what the model wrote, and `tool_call_error` beside `finish_reason` says what is wrong with it.
- Ember reads calls, it does not force them: a small model may answer in text where you expect a call.
- In a stream, a call arrives in one piece, when it is complete.
- Other models get status 400 when a request has `tools`.
- Agents send long prompts. With one model on a GPU, Ember makes room for them by itself; with several models, or on a CPU, set `--max-seq` ([memory](memory.md)).

## Why was this slow?

The `usage` of every reply has a part `ember`, and `GET /v1/requests` lists the last ones:

```json
{"seconds": {"total": 4.57, "waited": 0.0, "woke": 0.0, "read": 4.51, "wrote": 0.06},
 "prompt": {"tokens": 1557, "from_cache": 10, "read": 1547},
 "reply": {"tokens": 3, "per_second": 35.3, "longest_pause": 0.057}, "at_once": 1,
 "read_again": "about 1,536 tokens that were known had to be read again: the prompt changed at token 10 of 1,557, and what comes after a change counts as new. The place, in this prompt: \"…: 10:32. Line 0: …\""}
```

- `waited`: for other requests; `woke`: until the sleeping model was back; `read`: the prompt; `wrote`: the reply. `at_once`: most requests computed together with it.
- `read_again` is there when text that was known had to be read once more. The causes: something changed near the start of the prompt (often a date or a time: move it to the end), there was no room to keep the conversation, no state was saved before the change ([Qwen3.5 to 3.8](memory.md#saved-states)), or the model had been unloaded.
- `GET /v1/requests` also has `totals`, all your finished requests since the server started, and `most_expensive`, the three that took the most seconds to read and write. `totals.prompt.read_again` counts the known tokens that were read once more. In a terminal: `ember logs --totals`.
- Only your own requests count: with API keys, nobody learns about another key's prompts. The server's own output has numbers only, never any text ([the log](#what-the-server-prints)).

## What the server prints

A line when a request comes, one every 10 seconds while it runs, and one when it is done or refused:

```
12:04:31 #7 openai/gpt-oss-20b: started, prompt of 6,204 tokens, room for 65,536
12:04:41 #7 openai/gpt-oss-20b: writing, 590 tokens so far
12:04:44 #7 openai/gpt-oss-20b: done in 13.2 s, read 204 tokens in 0.2 s (6,000 from cache), wrote 815 tokens at 63 per second, tool call
12:05:02 refused, 401: GET /v1/requests: No API key, or a wrong one
```

`room` is the longest conversation this server takes, prompt and reply together (`--max-seq`).

If a prompt is an earlier one with a change in it, a second line says so **before** the prompt is read, so that you can stop the agent:

```
12:06:10 #9 openai/gpt-oss-20b: the prompt changed at token 795, so about 8,912 known tokens behind it are read again
```

It comes from 1,024 such tokens on. `GET /v1/requests` shows the place, once the request is done.

`--no-log-requests` turns it off (in the file: `log-requests: false`). To keep it: `ember serve ... 2>> ember.log`.

## Keys

Without keys everybody who reaches the port is let in. By default that is only your own machine. Before you use `--host 0.0.0.0`, set keys:

```yaml
# ember.yaml
host: 0.0.0.0
api-key: 5f0c...               # `ember config` writes a file with a new key; at least 16 characters
```

Not in a file? `export EMBER_API_KEY=$(openssl rand -hex 24)` before `ember serve` does the same. There is no flag for it, because every user of a machine can see the flags of a command.

The one who asks sends the key:

| | |
|---|---|
| curl | `curl http://localhost:8000/v1/models -H "Authorization: Bearer YOUR_KEY"` |
| Python | `OpenAI(base_url="http://localhost:8000/v1", api_key="YOUR_KEY")` |
| OpenCode | on the same machine `ember connect opencode` finds it; from elsewhere [with `EMBER_API_KEY`](agents.md#another-port-a-key-another-machine) |
| `ember chat` | the same |
| the chat page | its settings have a field for the key |

For several people, a file with one line per key, `ember serve ... --api-keys-file keys.txt`:

```
# name   key                 limits and rights (all optional)
alice    sk-alice-0123456789  requests-per-minute=60  requests-at-once=4
ops      sk-ops-0123456789    admin
```

- The client sends `Authorization: Bearer KEY`, as all OpenAI clients do.
- A wrong key gets 401, a key over its limit 429 with `Retry-After`. Errors look like OpenAI's: `{"error": {"message": ..., "type": ..., "code": ...}}`.
- Sleep, wake and unload need a key marked `admin`. `api-key` and keys from `EMBER_API_KEY` are admin keys. `/metrics` needs a key; `/health` and the chat page do not.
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
