# Coding agents

Let a coding agent work with a model on your own GPU. You start Ember, tell the agent where it is, and work as usual.

## 1. Start Ember

```bash
ember serve openai/gpt-oss-20b -d
```

On a card with 24 GB, Ember makes room for conversations of 65,536 tokens by itself. An agent needs that: its first message alone was about 6,200 tokens. At the start it prints how many such conversations fit ([memory](memory.md)). For another model, see [which model](#which-model).

Two settings are useful for agents. `--max-tokens 8192` allows long replies when the agent names no limit, and `--sleep-after off` keeps the model on the GPU while you think:

```bash
ember serve openai/gpt-oss-20b -d --max-tokens 8192 --sleep-after off
```

## 2. Connect OpenCode

Go to your project's folder and run:

```bash
ember connect opencode
```

It asks Ember which models it has and writes them into OpenCode's settings, `opencode.json`. Then start OpenCode in the same folder:

```bash
opencode
```

Ember's model is chosen already. Write a small task, and watch Ember work in another terminal with `ember logs -f`: a line when a request comes, while it runs, and when it is done.

### Another port, a key, another machine

| Your Ember | What you run |
|---|---|
| on this machine, any port, with `api-key` in its file or without a key | `ember connect opencode`: it finds both |
| on another machine | `ember connect opencode --url http://HOST:8000`. It asks for the key once. On HOST, Ember must run with `host: 0.0.0.0` |
| on another machine, and `ember` is not installed here | [the text for another machine](#opencode-on-another-machine) |
| only reachable by SSH | `ssh -N -L 8000:localhost:8000 USER@HOST` in one terminal; then `ember connect opencode` |

The key itself is never written into `opencode.json`. OpenCode reads it each time it starts, from a file only you can read (`~/.local/state/ember/keys`), or from `EMBER_API_KEY` if you have set that.

### OpenCode on another machine

Ember runs on a server, OpenCode on your laptop. On the server, with the address your laptop uses for it:

```bash
ember connect opencode --print --address http://HOST:8000
```

This prints a block of text. Copy all of it into a terminal on your laptop (Linux or macOS, with Python 3). It asks for the key, adds Ember to OpenCode's settings for all folders, keeps a copy of the old file, and checks that Ember answers. The key is not in the text.

### Ember in the menus of OpenCode

- **`/models`** lists Ember's models, after `ember connect opencode`. Change the model there.
- **`/connect`** does not list Ember. That list is made by OpenCode, for services it knows. In OpenCode 1 its entry "Other" only stores a key, and you still need the settings file. `ember connect` writes that file for you.
- **"Custom provider"** in the app of OpenCode 2 has fields for an address and a model, but saving may fail with "Custom providers are unavailable on this server" ([a known fault](https://github.com/anomalyco/opencode/issues/50650)). Use `ember connect opencode --global`, then start the app again.
- **In every folder:** `ember connect opencode --global` writes `~/.config/opencode/opencode.json` instead.

**Good to know**

- **A new file lets OpenCode use only Ember,** so that nothing goes to a cloud model by accident. To see your other providers too, take the line `enabled_providers` out.
- **You already have the file?** What is in it stays, and a copy is kept as `opencode.json.bak`. If the file has comments, Ember leaves it alone and prints the part to add.
- **You started Ember with another model, port or `--max-seq`?** Run the command again.
- **Extra tool servers cost time.** They make every message longer. With two of them our first message had 35,848 tokens.

We ran whole coding tasks with OpenCode 1.19.6. With OpenCode 2.7.0 we checked `ember connect`, a key, another port and a simple question.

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

## 3. Or connect another agent

Ember has the text ready, with your server's address, model and lengths in it:

| You type | You get |
|---|---|
| `ember connect` | the address, the model, and whether a key is needed (`--show-key` shows it) |
| `ember connect prompt` | a message to copy into any agent: it then sets itself up |
| `ember connect aider`, `cline` or `continue` | the settings for that agent |

For an agent on another machine, add `--address http://HOST:8000`, the address that machine uses. The key is never in the text unless you ask with `--show-key`.

### By hand

Every agent that can use an "OpenAI-compatible" server works the same way. It needs three values:

| Setting | Value |
|---|---|
| Base URL | `http://localhost:8000/v1` (with `/v1` at the end, and your port) |
| API key | your key; without one any text, for example `none` |
| Model | `openai/gpt-oss-20b`, as `curl http://localhost:8000/v1/models` shows it |

**Aider**, in a terminal. Put `openai/` in front of the model's name, also if it begins with that already:

```bash
export OPENAI_API_BASE=http://localhost:8000/v1
export OPENAI_API_KEY=none
aider --model openai/openai/gpt-oss-20b
```

**Cline**, in VS Code: open its settings (the gear) and choose the API provider **OpenAI Compatible**. Fill in the three values. Under *Model Configuration*, set the context window to the number that Ember printed, for example 65536.

**Continue**, in VS Code or JetBrains: add this to its `config.yaml`:

```yaml
models:
  - name: Ember
    provider: openai
    model: openai/gpt-oss-20b
    apiBase: http://localhost:8000/v1
    apiKey: none
    capabilities: [tool_use]
    roles: [chat, edit, apply]
```

**T3 Code** is an app that runs other agents, OpenCode among them. Run `ember connect opencode --global`, switch OpenCode on in T3 Code's settings for providers, and choose Ember's model there. We have not run this yet.

**Your own agent:** [call Ember from Python](apps.md#call-it-from-python), with [tools](api.md#tool-calling).

**What we tested:** OpenCode with whole tasks; Aider 0.86.2 only for its connection, with a small model. The settings for Cline and Continue are from their own guides; we have not run them.

**These do not work yet:**

- agents that need Anthropic's API or OpenAI's Responses API, such as Claude Code and Codex: Ember speaks OpenAI's chat completions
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

First the whole picture, on the machine where Ember runs: all requests since the start, and the three that cost the most, with the reason.

```bash
ember logs --totals
```

Then each of the last requests:

```bash
curl http://localhost:8000/v1/requests
curl http://localhost:8000/v1/requests -H "Authorization: Bearer $EMBER_API_KEY"      # if Ember has a key
```

| What you see | What it means | What to do |
|---|---|---|
| `read` is large, with `read_again` | something near the start of the prompt changes at every step, often a date or a time | move it to the end; the report shows the place |
| `read_again` says there was no room | the conversation could not be kept | raise `--prefix-cache-mb` |
| `read_again` speaks of a saved state | an older message was changed (Qwen3.5 to 3.8) | nothing, if you changed it yourself; [why](memory.md#saved-states) |
| `waited` is large | other requests were first | |
| `woke` is large | the model was asleep | `--sleep-after off` keeps it on the GPU |

All fields: [why was this slow?](api.md#why-was-this-slow)

**If you write the agent yourself, order its prompt by how often each part changes.** Ember reuses a prompt from its first token up to the first difference, and nothing behind that.

- What never changes comes first, then what was added, and the date or the time last.
- Several agents that read the same files: put the files first and each agent's own instructions after them. Then the files are read once for all. With the instructions first, each agent reads all the files again.

## When a call goes wrong

- **The call is not valid:** the reply has exactly what the model wrote in `content`, and `tool_call_error` says what is wrong with it.
- **The reply is empty:** look at `finish_reason`. `length` means that the model was still thinking when it reached `max_tokens`.

More in [tool calling](api.md#tool-calling).
