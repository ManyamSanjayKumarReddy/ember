# The config file

`ember.yaml` holds everything about your server in one place: which model, on which port, with which key. You write it once and start Ember without long commands.

## Make it, check it, use it

```bash
ember config > ember.yaml      # 1. writes a file to begin with
vi ember.yaml                  # 2. change what you want, with any editor
ember config ember.yaml        # 3. checks it and shows what is set
ember serve -d                 # 4. starts Ember with the ember.yaml of this folder
```

From another folder, name the file: `ember serve -d --config /path/to/ember.yaml`. 
## Change it while Ember runs

```bash
ember restart --config ember.yaml
```

Ember reads and checks the file first. If something in it is wrong, it says so, and the server that runs goes on. If all is well, the old server stops and the new one starts in the background. For some seconds, or minutes with a large model, nothing answers.

| You type | What happens |
|---|---|
| `ember restart --config ember.yaml` | the server gets the settings of this file, however it was started before |
| `ember restart` | the same command again. If that used an `ember.yaml`, it is read again |
| `ember serve -d` while the model runs already | nothing is loaded twice: Ember says where it runs |
| `ember restart 8000 --config ember.yaml` | names the server by its port, when several are running |

The model is not downloaded again: it is on your disk. It is loaded from there into the GPU again.

## The whole file

This is what `ember config` writes:

```yaml
# Ember's settings. Start with: ember serve --config ember.yaml
model: openai/gpt-oss-20b      # a name from huggingface.co, a folder or a .gguf file; this one needs a GPU with 24 GB

host: 127.0.0.1                # 0.0.0.0 lets other machines in; then set a key
port: 8000
#api-key: a-key-with-16-or-more-characters
#api-keys-file: keys.txt       # a key for each person, in a file of its own

#models-dir: /data/models      # keep downloaded models on another disk
#quant: q4                     # weights in 4 bits; without this line Ember does it when 16 bits do not fit
#max-seq: 65536                # longest conversation, in tokens; without this line, as much as fits
#kv-cache-mb: 6300             # GPU memory for conversations; without this line, room for up to 3 of the longest
sleep-after: 300               # seconds without requests until the model leaves the GPU; off = never

max-tokens: 8192               # longest reply, if a request does not say
#temperature: 0.7              # how much chance is in the replies, 0 = none; without this line, as the model's makers say
#log-requests: false           # no line in the log for each request

# A # in front switches a line off. After a change: ember restart --config ember.yaml. All other settings: ember config --all
```

- **Each line is `name: value`,** with a space after the colon.
- **`#` switches a line off.** What comes after a `#` is only a comment. To use a line such as `#max-seq: 65536`, take away the `#`.
- **Only `model` is needed.** For every line that is missing, Ember uses its default.

## Each line, explained

### model

```yaml
model: Qwen/Qwen2.5-7B-Instruct
```

What to serve. It can be:

| You write | What it is |
|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | a name from huggingface.co; Ember downloads it at the first start |
| `/data/my-model` | a folder with `config.json` and `.safetensors` files |
| `/data/model-q4_k_m.gguf` | a GGUF file; it runs on the CPU |

[Which models run](models.md), and [what fits on your GPU](memory.md).

### host

```yaml
host: 127.0.0.1
```

Who can reach Ember. There are two usual values:

| Value | Who can connect |
|---|---|
| `127.0.0.1` (default) | only programs on this machine |
| `0.0.0.0` | other machines too. Set `api-key` as well, or everybody who can reach the machine can use the model |

### port

```yaml
port: 8000
```

The number at the end of the address: with `port: 9000` the chat page is `http://localhost:9000` and the API `http://localhost:9000/v1`. Change it when 8000 is taken, or for a second server. Default: 8000.

### api-key

```yaml
api-key: 5f0c9b...
```

The key that every request must send. `ember config` puts a new random one in the file each time; take away the `#` in front of it. It needs at least 16 characters.

- **On this machine** `ember chat` and `ember connect opencode` find the key by themselves.
- **From elsewhere** send it along: `curl http://HOST:8000/v1/models -H "Authorization: Bearer YOUR_KEY"`
- **Keep the file private:** `ember config > ember.yaml` makes a file that only you can read. For one you wrote yourself: `chmod 600 ember.yaml`. Do not commit it to git.
- **Not in a file?** Leave the line out and set `EMBER_API_KEY` in the terminal before `ember serve`.
- **A key for each person:** see [a server for a team](#a-server-for-a-team).

### api-keys-file

```yaml
api-keys-file: keys.txt
```

A file with a key for each person, instead of one key for all. How it looks: [a server for a team](#a-server-for-a-team). For yourself alone, `api-key` is enough.

### models-dir

```yaml
models-dir: /data/models
```

The folder for downloaded models, and for the 4-bit weights that Ember makes. Use it when your home disk is small: gpt-oss-20b needs 14 GB. Default: Hugging Face's usual folder, `~/.cache/huggingface`.

### quant

```yaml
quant: q4
```

How exactly the model's weights are kept:

| Value | What it means |
|---|---|
| no such line | Ember decides: 16 bits, or 4 bits when 16 do not fit or leave little room for long conversations |
| `q4` | 4 bits: a quarter of the memory and faster, a little less exact. For GPUs |
| `none` | 16 bits on a GPU, also when little room is left |
| `int8` | 8 bits. For CPUs |

gpt-oss-20b comes in 4 bits already; there `q4` changes nothing.

### max-seq

```yaml
max-seq: 65536
```

The longest conversation, in tokens: everything that was said, and the reply. 1,000 tokens are about 750 English words. Longer needs more GPU memory.

Without this line Ember takes what fits, up to 65,536, for one model on a GPU. With several models, or on a CPU, it is 4,096: set it yourself there. A coding agent should have 32,768 or more.

### kv-cache-mb

```yaml
kv-cache-mb: 6300
```

The GPU memory for all conversations together, in MB. More of it means more or longer conversations at once, and less that must be read again.

Without this line, one model on a GPU gets room for up to three of the longest conversations. Set it when another program needs part of the GPU, or when Ember says that a conversation does not fit. How much one conversation takes: [Memory](memory.md).

### max-tokens

```yaml
max-tokens: 8192
```

The longest reply, in tokens, when a request does not say it. If replies stop in the middle, raise it. The file starts with 8192; without the line it is 512.

### sleep-after

```yaml
sleep-after: 300
```

After so many seconds without a request, the model leaves the GPU and waits in RAM. The next request wakes it. `off` keeps it on the GPU all the time. Default: 300.

### temperature

```yaml
temperature: 0.7
```

How much chance is in the replies. `0` takes the likeliest word each time; `1` and more gives more variety. Without this line Ember uses what the model's makers recommend. A program that sends its own temperature gets that one.

### log-requests

```yaml
log-requests: false
```

`ember logs` shows a line when a request comes, while it runs, and when it is done. `false` switches these lines off. What people write is never in the log.

## Ready-made files

Take one, change the model, and save it as `ember.yaml`.

### For a coding agent

One model on a card with 24 GB, always awake:

```yaml
model: openai/gpt-oss-20b
port: 8000
max-tokens: 8192               # agents write long replies
sleep-after: off               # stays on the GPU while you think
```

Then, in your project: `ember connect opencode`. For other agents, `ember connect` shows what to copy. More: [Coding agents](agents.md).

### Without a GPU

```yaml
model: Qwen/Qwen2.5-0.5B-Instruct
max-seq: 8192
max-tokens: 2048
```

### On a second disk

For machines with a small system disk and a large `/data`:

```yaml
model: openai/gpt-oss-20b
models-dir: /data/models
```

### A server for a team

Every person gets a key of their own. The keys are in a second file:

```yaml
model: openai/gpt-oss-20b
host: 0.0.0.0
api-keys-file: keys.txt
requests-per-minute: 60        # for each key
requests-at-once: 4            # for each key
sleep-after: off
```

`keys.txt` has a line for each person: a name and a key. `openssl rand -hex 24` makes a key.

```
alice   2f7d0c...
bob     91ab3e...   requests-per-minute=20
ops     c04d88...   admin
```

`admin` may also put models to sleep and wake them. `chmod 600 keys.txt` keeps it private. More: [keys](api.md#keys).

### Several models

`models:` with a list, instead of `model:`. Each can have a name and settings of its own:

```yaml
port: 8000
models:
  - model: Qwen/Qwen2.5-7B-Instruct
    name: big                  # requests ask for "big"
    quant: q4                  # 4 bits: a quarter of the memory
    max-seq: 16384
  - model: Qwen/Qwen2.5-0.5B-Instruct
    name: small
    sleep-after: 60
kv-cache-mb: 1024              # memory for conversations, for each model
```

The spaces at the beginning of a line matter: what belongs to a model stands under its `model:`. If the models do not all fit on the GPU, the one unused for longest makes room; if two are busy at once, they take turns.

### Memory set by hand

Ember chooses these by itself. Set them when it must be the same on every start:

```yaml
model: openai/gpt-oss-20b
max-seq: 65536
kv-cache-mb: 6300              # GPU memory for all conversations: about 2 of 65,536 tokens with this model
prefix-cache-mb: 6300          # how much of it finished ones may keep for their next turn
```

Every model needs other numbers: take the three lines out when you change the model. More: [Memory](memory.md).

## When something is wrong

Ember reads the file before it loads anything, and names the line:

| You see | What to do |
|---|---|
| `line 3: there is no setting 'prot' at the top; did you mean 'port'?` | A name is spelled wrong |
| `line 1: port must be a whole number, not 'many'` | The value does not fit |
| `` `model:` is for one model, `models:` for several; this file has both `` | Keep one of the two |
| `this is not valid YAML` | Often a missing space after a colon, or a wrong indent |
| `api-key: a key needs at least 16 characters` | Take the one from the message, or from `ember config` |

## The file, or a flag?

Both know the same names. A flag wins, for this one start: `ember serve -d --port 9000`. The key is the exception: it has no flag, because every user of a machine can see the flags of a command.

There are more settings, which you rarely need: [All settings](configuration.md).
