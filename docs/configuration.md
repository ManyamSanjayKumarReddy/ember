# Configuration

One file holds your settings. Make it, change it, start Ember with it:

```bash
ember config > ember.yaml          # writes the file
ember config ember.yaml            # checks it, after you changed it
ember serve -d                     # in this folder; from elsewhere: ember serve -d --config path/to/ember.yaml
```

## The file

```yaml
# Ember's settings. Start with: ember serve --config ember.yaml
model: openai/gpt-oss-20b      # a name from huggingface.co, a folder or a .gguf file; this one needs a GPU with 24 GB

host: 127.0.0.1                # 0.0.0.0 lets other machines in; then set a key
port: 8000
#api-key: a-key-with-16-or-more-characters

#models-dir: /data/models      # keep downloaded models on another disk
#max-seq: 65536                # longest conversation, in tokens; without this line, as much as fits
max-tokens: 8192               # longest reply, if a request does not say
sleep-after: 300               # seconds without requests until the model leaves the GPU; off = never

# A # in front switches a line off. All other settings: ember config --all
```

Only `model` is needed. These are the lines people change:

| Line | When you change it |
|---|---|
| `model` | another model: [which ones run](models.md), [what fits on your GPU](memory.md) |
| `host` | `0.0.0.0` when other machines should reach Ember. Set a key then |
| `port` | 8000 is taken, or you want a second server |
| `api-key` | with `host: 0.0.0.0`. `ember config` puts a new random key there each time; take away the `#` |
| `models-dir` | the home disk is small: models go to this folder instead |
| `max-seq` | to have the same length on every machine; without it Ember takes what fits, up to 65,536 on a GPU |
| `max-tokens` | long replies get cut, or you want short ones |
| `sleep-after` | `off`: always on the GPU, the first reply after a break is quicker. A number: the GPU is free for others after so many seconds |

- **A key in the file** can be read by whoever can read the file: `chmod 600 ember.yaml`, and do not commit it. Ember warns you if others can read it. To keep it out of the file, set `EMBER_API_KEY` instead.
- **A mistake** is found before anything is loaded: `ember.yaml, line 3: there is no setting 'prot' at the top; did you mean 'port'?`
- **For once something else:** a flag has the same name and wins over the file: `ember serve -d --port 9000`

## More memory for conversations

Ember chooses this by itself. To fix it, for example for a coding agent with gpt-oss-20b on 24 GB:

```yaml
model: openai/gpt-oss-20b
max-seq: 65536                 # longest conversation
kv-cache-mb: 6300              # room for all conversations: about 2 of 65,536 tokens with this model
prefix-cache-mb: 6300          # how much of it finished ones may keep for their next turn
```

Every model needs a different amount: take these lines out when you change the model. More: [Memory](memory.md).

## Several models

With more than one, `models:` is a list, and each can have settings of its own:

```yaml
models:
  - model: Qwen/Qwen2.5-7B-Instruct
    name: big                 # what requests call it
    quant: q4
  - model: Qwen/Qwen2.5-0.5B-Instruct
    name: small
    sleep-after: 60
kv-cache-mb: 1024             # for each of them
```

The same without a file: `ember serve "Qwen/Qwen2.5-7B-Instruct,name=big,quant=q4" "Qwen/Qwen2.5-0.5B-Instruct,name=small,sleep-after=60" --kv-cache-mb 1024`

A request names the model it wants. If they do not all fit on the GPU, the one unused for longest makes room; if two are busy at once, they take turns of `turn` seconds.

## Every other setting

You rarely need these. They work in the file (`turn: 5`), as a flag (`--turn 5`) and in the environment (`EMBER_TURN=5`). `ember config --all` prints them as a file.

**Server**

| Setting | What it does |
|---|---|
| `api-keys-file` | Several keys: a file with a line for each: name key [requests-per-minute=60] [requests-at-once=4] [admin]. |
| `requests-per-minute` | Limit for each key without its own (default: none) |
| `requests-at-once` | Limit for each key without its own (default: none) |
| `log-requests` | A line in the server's output when a request comes, every 10 seconds while it runs, and when it is done; never any of its text. Default: `true`. |

**How models run**

| Setting | What it does |
|---|---|
| `device` | cpu or cuda; auto = cuda if there is a GPU and the model fits. Default: `auto`. |
| `dtype` | Numbers the model computes with; auto = bfloat16 on a GPU, float32 on a CPU. Default: `auto`. |
| `quant` | Weights in fewer bits. q4 = 4 bits, for GPUs, made at the first start; int8 = 8 bits, for CPUs; gguf = a .gguf file's own formats; none = as dtype says; auto = on a GPU none, or q4 if that does not fit or leaves little room; on a CPU int8; gguf for .gguf files. Default: `auto`. |
| `max-batch` | Most requests computed together (default: 128 on cuda, 8 on cpu) |
| `threads` | CPU threads (default: the fast cores) |
| `prefill` | int8 on a CPU: how prompts are read. w8a8 = 2-2.6x faster, +0.5% perplexity; w8a16 = exact; auto = w8a8 where the CPU can. Default: `auto`. |
| `prefill-chunk` | Prompt tokens read per step (default: 8192 on cuda, 256 on cpu) |
| `warmup` | Run every step shape once before serving (default: true on cuda) |

**Memory**

| Setting | What it does |
|---|---|
| `kv-cache-mb` | Memory for running conversations and those kept for their next turn (default: one model on a GPU: room for up to 3 of the longest; else 2048) |
| `prefix-cache-mb` | How much of it finished conversations may keep, so that their next turn is not read again; 0 = none (default: one model on a GPU: all of it; else 512) |
| `kv-ram-mb` | RAM for conversations that leave the GPU (default: up to 4096 if the model can sleep, on a CPU up to prefix-cache-mb, else 0) |
| `gpu-mb` | Several models: what those awake at once may take (default: all that is free) |
| `ram-reserve-mb` | With less RAM than this available, sleeping models move to files on disk, the longest unused first (default: a tenth of the RAM; 0 = never) |
| `turn` | Several busy models that do not fit together: seconds each holds the GPU while another waits. Default: `2`. |

**Speculative decoding**

| Setting | What it does |
|---|---|
| `draft` | Who guesses the next tokens (speculative decoding, when it pays): ngram = copies from the text; the name or folder of a smaller model with the same tokenizer, or of an EAGLE-3 / P-EAGLE head (these copy too); none. Default: `ngram`. |
| `spec-k` | Most tokens guessed per round (default: ngram 15 on cuda, 8 on cpu; a draft model 7, 4) |
| `fixed-k` | Always guess spec-k tokens, instead of as many as pay. Default: `false`. |

**Replies, where a request does not say it itself**

| Setting | What it does |
|---|---|
| `temperature` | How much chance decides the next token; 0 = always the likeliest (default: the model's own setting) |
| `top-k` | Choose among the k likeliest tokens; 0 = all (default: the model's own) |
| `top-p` | Choose among the likeliest tokens that together have this probability (default: the model's own) |
| `min-p` | Leave out tokens less likely than this share of the likeliest one (default: 0) |
| `repetition-penalty` | Above 1: tokens that were there already get less likely (default: the model's own) |
| `seed` | The same number gives the same random choices. |

**Which one counts,** the strongest first: a model's own entry on the command line (`"Qwen/Qwen2.5-1.5B-Instruct,quant=q4"`), a flag, the file, the environment, Ember's default. In the file, a model's own entry wins over the top.

## Environment variables without a setting

| Variable | What it sets |
|---|---|
| `EMBER_API_KEY` | the API key, or several with commas ([keys](api.md#keys)) |
| `EMBER_CONFIG` | the file, as `--config` |
| `EMBER_MODEL` | the model when none is named |
| `EMBER_SLEEP_DIR` | where sleeping models write their files (default `~/.cache/ember`) |
| `HF_TOKEN`, `HF_HOME` | Hugging Face's own: the sign-in for gated models, and where models are kept without `models-dir` |
