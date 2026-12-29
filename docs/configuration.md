# Configuration

A setting can come from five places. The strongest first:

1. a model's own entry on the command line: `ember serve "Qwen/Qwen2.5-1.5B-Instruct,quant=q4"`
2. a flag: `--quant q4`
3. the YAML file, `ember serve --config ember.yaml`: a model's entry, then the top of the file
4. an environment variable: `EMBER_QUANT=q4` (`EMBER_` and the setting's name)
5. Ember's default

The names are the same everywhere (`kv-cache-mb`, `--kv-cache-mb`, `EMBER_KV_CACHE_MB`). `ember serve --help` lists them all.

```bash
ember config > ember.yaml          # a file with every setting, each switched off with a #
ember config ember.yaml            # checks a file and shows what it changes
ember serve --config ember.yaml
```

A mistake is found before anything is loaded: `ember.yaml, line 3: there is no setting 'kv-cache-md' at the top; did you mean 'kv-cache-mb'?`

## One model, one file

A whole server for a coding agent. Save it as `ember.yaml`:

```yaml
model: openai/gpt-oss-20b     # a name from huggingface.co, a folder or a .gguf file

# where it listens
host: 127.0.0.1               # 0.0.0.0 lets other machines in; then set a key
port: 8000                    # change it here, or with --port 9000

# how long things may be
max-seq: 65536                # longest conversation, in tokens: prompt and reply
max-tokens: 8192              # longest reply, if a request does not say

# memory on the GPU
kv-cache-mb: 6300             # room for all conversations: about 2 of 65,536 tokens with this model
prefix-cache-mb: 6300         # how much of it finished ones may keep for their next turn

sleep-after: off              # stay on the GPU; or seconds without requests, for example 600
```

```bash
ember config ember.yaml              # checks it and shows what it changes
ember serve --config ember.yaml
ember serve --config ember.yaml --port 9000      # a flag wins over the file
```

- **Only `model` is needed.** Leave out `max-seq`, `kv-cache-mb` and `prefix-cache-mb`, and Ember chooses them for your GPU. Set them when you want the same every time.
- **The key does not go into this file.** Set `EMBER_API_KEY`, or name a file with keys: `api-keys-file: keys.txt` ([keys](api.md#keys)).
- **For another model** change the first line and take out the three memory lines, since every model needs a different amount ([memory](memory.md)).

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

## Memory

A model needs its weights, `kv-cache-mb` for the conversations, and 1 to 2 GB to work in. The KV cache of Qwen2.5-1.5B takes 28 KB per token in 16 bits, that of the 7B 56 KB: the default of 2048 MB holds 75,000 or 37,000 tokens of all users together.
When it is full, new requests wait. More, with examples for a 24 GB card: [Memory](memory.md).

## Every setting

What `ember config` prints. `[per model]` can also stand in a model's entry.

```yaml
# Ember's settings. Start with: ember serve --config ember.yaml
# Every setting is here with its default; take away the # in front of one to change it. An empty value: Ember decides.
# A flag (--port 9000) wins over this file, this file over an environment variable (EMBER_PORT).

# The model to serve. For one model this line is enough; `model: NAME` does the same.
# Names come from huggingface.co; a folder or a .gguf file works too. With several models, settings marked [per model] can
# also stand in a model's entry, and count for that model alone.
models:
  - Qwen/Qwen2.5-1.5B-Instruct
  # - model: Qwen/Qwen2.5-0.5B-Instruct
  #   name: small             # what requests call it
  #   sleep-after: 60

# ---- Server

# address to listen on; 0.0.0.0 lets other machines in
#host: 127.0.0.1

# port to listen on
#port: 8000

# file with the API keys that are let in, a line for each: name key [requests-per-minute=60] [requests-at-once=4]
# [admin]. One key alone can also stand in the environment, as EMBER_API_KEY (default: no keys, everybody is let in)
#api-keys-file:

# limit for each key without its own (default: none)
#requests-per-minute:

# limit for each key without its own (default: none)
#requests-at-once:

# a line in the server's output when a request comes, every 10 seconds while it runs, and when it is done; never any
# of its text
#log-requests: true

# ---- How models run

# cpu or cuda; auto = cuda if there is a GPU and the model fits
#device: auto

# numbers the model computes with; auto = bfloat16 on a GPU, float32 on a CPU [per model]
#dtype: auto

# weights in fewer bits. q4 = 4 bits, for GPUs, made at the first start; int8 = 8 bits, for CPUs; gguf = a .gguf
# file's own formats; none = as dtype says; auto = on a GPU none, or q4 if that does not fit or leaves little room; on
# a CPU int8; gguf for .gguf files [per model]
#quant: auto

# longest conversation, in tokens (prompt and reply) (default: one model on a GPU: up to 65536, as the memory allows;
# else 4096) [per model]
#max-seq:

# most requests computed together (default: 128 on cuda, 8 on cpu) [per model]
#max-batch:

# CPU threads (default: the fast cores)
#threads:

# int8 on a CPU: how prompts are read. w8a8 = 2-2.6x faster, +0.5% perplexity; w8a16 = exact; auto = w8a8 where the
# CPU can [per model]
#prefill: auto

# prompt tokens read per step (default: 8192 on cuda, 256 on cpu) [per model]
#prefill-chunk:

# run every step shape once before serving (default: true on cuda) [per model]
#warmup:

# ---- Memory

# memory for running conversations and those kept for their next turn (default: one model on a GPU: room for up to 3
# of the longest; else 2048) [per model]
#kv-cache-mb:

# how much of it finished conversations may keep, so that their next turn is not read again; 0 = none (default: one
# model on a GPU: all of it; else 512) [per model]
#prefix-cache-mb:

# RAM for conversations that leave the GPU (default: up to 4096 if the model can sleep, on a CPU up to prefix-cache-
# mb, else 0) [per model]
#kv-ram-mb:

# seconds without requests before a model leaves the GPU for RAM (on a CPU: RAM for a file); the next request wakes
# it. off = never [per model]
#sleep-after: 300

# several models: what those awake at once may take (default: all that is free)
#gpu-mb:

# with less RAM than this available, sleeping models move to files on disk, the longest unused first (default: a tenth
# of the RAM; 0 = never)
#ram-reserve-mb:

# several busy models that do not fit together: seconds each holds the GPU while another waits
#turn: 2

# ---- Speculative decoding

# who guesses the next tokens (speculative decoding, when it pays): ngram = copies from the text; the name or folder
# of a smaller model with the same tokenizer, or of an EAGLE-3 / P-EAGLE head (these copy too); none [per model]
#draft: ngram

# most tokens guessed per round (default: ngram 15 on cuda, 8 on cpu; a draft model 7, 4) [per model]
#spec-k:

# always guess spec-k tokens, instead of as many as pay [per model]
#fixed-k: false

# ---- Replies, where a request does not say it itself

# how much chance decides the next token; 0 = always the likeliest (default: the model's own setting) [per model]
#temperature:

# choose among the k likeliest tokens; 0 = all (default: the model's own) [per model]
#top-k:

# choose among the likeliest tokens that together have this probability (default: the model's own) [per model]
#top-p:

# leave out tokens less likely than this share of the likeliest one (default: 0) [per model]
#min-p:

# above 1: tokens that were there already get less likely (default: the model's own) [per model]
#repetition-penalty:

# longest reply, in tokens [per model]
#max-tokens: 512

# the same number gives the same random choices [per model]
#seed:
```

## Environment variables without a setting

| Variable | What it sets |
|---|---|
| `EMBER_API_KEY` | the API key, or several with commas ([keys](api.md#keys)) |
| `EMBER_CONFIG` | the file, as `--config` |
| `EMBER_MODEL` | the model when none is named |
| `EMBER_SLEEP_DIR` | where sleeping models write their files (default `~/.cache/ember`) |
| `HF_HOME`, `HF_TOKEN` | Hugging Face's own: where models are kept, and the sign-in for gated ones |
