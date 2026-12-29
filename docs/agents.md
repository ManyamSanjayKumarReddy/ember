# Coding agents

Let a coding agent work with a model on your own GPU. You start Ember, tell the agent where it is, and work as usual.

## 1. Start Ember

```bash
ember serve openai/gpt-oss-20b --max-seq 65536 \
  --kv-cache-mb 6000 --prefix-cache-mb 6000
```

This is what we tested, on an NVIDIA L4 with 24 GB. An agent needs room for long conversations: its first message alone was about 6,200 tokens. Without the options, Ember chooses that room by itself, as large as your GPU allows.

For another model, see [which model](#which-model). When Ember starts, it prints how many full conversations fit, and what to change if they do not ([memory](memory.md)).

## 2. Connect your agent

### OpenCode

Open a second terminal, go to your project's folder, and run:

```bash
ember connect opencode
```

It asks Ember which models it has and writes them into OpenCode's settings, `opencode.json`. Then start OpenCode in the same folder:

```bash
opencode
```

**Good to know**

- **For all your projects at once:** `ember connect opencode --global`. It writes `~/.config/opencode/opencode.json`.
- **You already have the file?** What is in it stays, and a copy is kept as `opencode.json.bak`. If the file has comments, Ember leaves it alone and prints the part to add.
- **You started Ember with another model or another `--max-seq`?** Run the command again.
- **Ember is on another machine:** `--url http://HOST:8000`. If it has a key, set `EMBER_API_KEY` first.
- **Extra tool servers cost time.** They make every message longer. With two of them our first message had 35,848 tokens.

We ran whole coding tasks with OpenCode 1.19.6. With OpenCode 2.6.7 we checked `ember connect` with a simple question.

### OpenCode by hand

This is the file that the command writes. You can also write it yourself:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "enabled_providers": ["ember"],
  "model": "ember/openai/gpt-oss-20b",
  "small_model": "ember/openai/gpt-oss-20b",
  "provider": {
    "ember": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Ember",
      "options": {
        "baseURL": "http://localhost:8000/v1",
        "apiKey": "none"
      },
      "models": {
        "openai/gpt-oss-20b": {
          "name": "gpt-oss-20b",
          "limit": {"context": 65536, "output": 8192}
        }
      }
    }
  }
}
```

- **Keep `enabled_providers`.** Without it OpenCode can use a cloud model of its own when it does not find your settings, and send it what it reads. That happened to us in a test.
- **`context` must not be larger than `--max-seq`** from step 1.

### Another agent

Look in its settings for "OpenAI-compatible", and fill in three values:

| Setting | Value |
|---|---|
| Base URL | `http://localhost:8000/v1` |
| API key | any text, for example `none` |
| Model | `openai/gpt-oss-20b` |

We have tested only OpenCode so far. These do not work yet:

- agents that need Anthropic's API or OpenAI's Responses API: Ember speaks OpenAI's chat completions
- agents that need structured output or `tool_choice: "required"`: they get a clear error

## Which model?

OpenCode had to repair a small Python project, add a feature with a test, and explain the files. One NVIDIA L4 with 24 GB, one run per task:

| Model | Repair | Feature | Explain | One reply, tokens/s |
|---|---|---|---|---|
| `openai/gpt-oss-20b` | ✓ | ✓ | ✓ | 63 |
| `Qwen/Qwen3.6-27B`, 4 bits | ✓ | ✓ | ✓ | 13 |
| `Qwen/Qwen3.5-9B`, 4 bits | ✓ | ✓ | ✓ | 36 |
| `Qwen/Qwen3-8B`, 4 bits | no | no | ✓ | |

This shows that they work. It is too little to say which model is best. In all these runs every step reused all of the step before.

**Start with gpt-oss-20b:** it is the quickest. To try one of the others:

```bash
ember serve Qwen/Qwen3.6-27B --max-seq 32768 --kv-cache-mb 3000 --prefix-cache-mb 3000
ember serve Qwen/Qwen3.5-9B --quant q4 --max-seq 65536 --kv-cache-mb 8000 --prefix-cache-mb 8000
```

The 27B is slow on this card: it took 28 s until the first token of the very first message, then 0.4 to 2.1 s at each step. Its first start takes long too ([models](models.md#the-newer-qwen-models)).

Tool calls work with Qwen2.5, Qwen3, Qwen3.5 to 3.8 and gpt-oss. Small models often answer in text where a call is expected.

## When it is slow

Ask Ember where the time of the last requests went:

```bash
curl http://localhost:8000/v1/requests
```

| What you see | What it means | What to do |
|---|---|---|
| `read` is large, with `read_again` | something near the start of the prompt changes at every step, often a date or a time | move it to the end; the report shows the place |
| `read_again` says there was no room | the conversation could not be kept | raise `--prefix-cache-mb` |
| `read_again` speaks of a saved state | an older message was changed (Qwen3.5 to 3.8) | nothing, if you changed it yourself; [why](memory.md#saved-states) |
| `waited` is large | other requests were first | |
| `woke` is large | the model was asleep | `--sleep-after off` keeps it on the GPU |

All fields: [why was this slow?](api.md#why-was-this-slow)

## When a call goes wrong

- **The call is not valid:** the reply has exactly what the model wrote in `content`, and `tool_call_error` says what is wrong with it.
- **The reply is empty:** look at `finish_reason`. `length` means that the model was still thinking when it reached `max_tokens`.

More in [tool calling](api.md#tool-calling).
