# Chat and your own apps

You do not need an agent to use Ember. Chat in the browser or the terminal, or call it from your own program.

## Start a model

```bash
ember serve Qwen/Qwen2.5-1.5B-Instruct -d
```

Any [model that runs](models.md) will do. On a small CPU machine take `Qwen/Qwen2.5-0.5B-Instruct`.

## Chat in the browser

Open <http://localhost:8000>. The chat page is part of Ember; there is nothing else to install.

## Chat in the terminal

With the server that is running:

```bash
ember chat
```

Without a server, name a model, and Ember loads it for this chat only: `ember chat Qwen/Qwen2.5-1.5B-Instruct`

For one question, also without a server:

```bash
ember run "Why is the sky blue?" --model Qwen/Qwen2.5-1.5B-Instruct
```

## Call it from Python

Ember speaks OpenAI's API, so OpenAI's own package works (`pip install openai`). Only the address is different:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(reply.choices[0].message.content)
```

To show the words as they come, add `stream=True`: [an example](api.md).

## Call it from anywhere

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

## Use another program

Most chat programs have a setting for an "OpenAI-compatible" server. Give it these values:

| Setting | Value |
|---|---|
| Base URL | `http://localhost:8000/v1` |
| API key | any text, for example `none` |

For Open WebUI there is a ready [compose file](docker.md#compose).

> [!NOTE]
> By default only your own machine can reach Ember. Before you let others in, [set a key](api.md#keys).
