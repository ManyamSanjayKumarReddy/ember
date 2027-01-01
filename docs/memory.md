# Memory

What fits on your GPU, and how Ember uses it. When Ember starts, it does this sum for you:

```
Memory: 17.3 GB weights + 3.1 GB conversations + 1.2 GB for work = 21.6 GB of 23.5 GB free. ...
```

If something does not fit, the next line says which setting to change.

## The three parts

| Part | How large | Setting |
|---|---|---|
| **Weights** | the model itself | `--quant q4` makes them 4 bits |
| **Conversations** (the KV cache) | what the model remembers of every text it is working on | `--kv-cache-mb` |
| **Work** | 1 to 2 GB, depending on the model | none |

`--max-seq` is the longest conversation, `--kv-cache-mb` the room for all of them together. An agent needs both to be large.

**With one model on a GPU, Ember chooses both by itself:** conversations of 65,536 tokens if two of them fit, otherwise shorter ones, and room for up to three. If the model in 16 bits leaves too little room for that, Ember takes 4 bits (`--quant none` keeps 16). What you set yourself is kept. With several models, or on a CPU, it is 4,096 tokens and 2,048 MB until you change it.

## How much a conversation takes

It depends on the model, in 16-bit numbers:

| Model | Weights | One token | 32,768 tokens | 65,536 tokens |
|---|---|---|---|---|
| `openai/gpt-oss-20b` | 13.8 GB | 48 KB | 1.5 GB | 3 GB |
| `Qwen/Qwen3.5-9B`, 4 bits | 7.0 GB | 32 KB | 1 GB | 2 GB |
| `Qwen/Qwen3.6-27B`, 4 bits | 17.3 GB | 64 KB | 2 GB | 4 GB |
| `Qwen/Qwen2.5-7B-Instruct` | | 56 KB | 1.8 GB | 3.5 GB |
| `Qwen/Qwen3-8B` | | 144 KB | 4.5 GB | 9 GB |

The first three ran on a card with 24 GB. The sizes per token are calculated from each model's `config.json`.

## Three starts for a 24 GB card

These are the settings we tested. Without them, Ember picks similar ones.

```bash
# fast, with long conversations
ember serve openai/gpt-oss-20b --max-seq 65536 --kv-cache-mb 6000 --prefix-cache-mb 6000

# a large model, one long conversation at a time
ember serve Qwen/Qwen3.6-27B --max-seq 32768 --kv-cache-mb 3000 --prefix-cache-mb 3000

# a smaller model, with room for several
ember serve Qwen/Qwen3.5-9B --quant q4 --max-seq 65536 --kv-cache-mb 8000 --prefix-cache-mb 8000
```

## What Ember keeps for the next message

An agent sends the whole conversation again at every step. Ember finds the part it knows and reads only the rest.

1. **On the GPU.** A finished conversation stays there, up to `--prefix-cache-mb`.
2. **In RAM.** When the GPU is full, the one that was not used for longest moves to RAM, up to `--kv-ram-mb` (by default up to 4 GB). Coming back is a copy, much quicker than reading again.
3. **Gone.** When RAM is full too, the oldest is forgotten and read again next time. [The report](api.md#why-was-this-slow) then says so.

Conversations are also kept while the model [sleeps](api.md#sleep-and-wake). A restart of Ember forgets them.

## Reading ahead while you type

gpt-oss and Qwen3 leave the thinking of earlier turns out of the next prompt. That changes the conversation in the middle, and everything after the change has to be read again when you send your next message.

Ember does not wait for that message. When a reply ends and nothing else is to do, it reads the changed part while you type. Any request stops this at once, or after a small step, and it goes on later.

- The log says so: `#5 openai/gpt-oss-20b: read 1,848 tokens ahead for the next message in 0.9 s`.
- It is work for nothing if you never answer. `--no-read-ahead` turns it off.
- Models that keep the thinking, or have none, do not need it, and nothing happens there.

## Saved states

Most layers of Qwen3.5 to 3.8 do not remember every token. They keep one **running state** that each new token changes, so long conversations take little memory. But a state cannot be cut back to an earlier place. Ember therefore saves copies of it where an agent's next message will begin:

- after the instructions and tools
- after the last thing you wrote
- before and after each reply

You do not have to set anything. Good to know:

| | Qwen3.5-9B | Qwen3.6-27B |
|---|---|---|
| One saved state | 53 MB | 150 MB |

- **Saved states are in RAM:** up to 4 GB, or a quarter of the free RAM if that is less.
- **Running requests need a state on the GPU.** These take up to a quarter of `--kv-cache-mb`, so a little less is left for conversations. Requests that find no place wait.
- **If you change an old message,** Ember goes on from the last saved state before the change. The report names the place.

## When memory is short

Try these in this order:

1. **`--quant q4`**, if the model still runs in 16 bits. Ember does it by itself when 16 bits do not fit.
2. **A smaller `--max-seq`** with a smaller `--kv-cache-mb`.
3. **A smaller model.** Ember without memory for conversations is slow for agents.

Several models at once: [several models](config-file.md#several-models). They take turns, and the idle ones sleep in RAM.
