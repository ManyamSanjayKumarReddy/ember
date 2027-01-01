# All settings

For most servers [the config file](config-file.md) is enough. This page lists everything else.

Every setting works in three ways, with the same name:

| Where | Example |
|---|---|
| in the config file | `turn: 5` |
| as a flag | `ember serve --turn 5` |
| in the environment | `EMBER_TURN=5` |

`ember config --all` prints them all as a file, with their defaults.

**These are explained on [the config file](config-file.md#each-line-explained):** `model`, `host`, `port`, `api-key`, `api-keys-file`, `models-dir`, `quant`, `max-seq`, `kv-cache-mb`, `sleep-after`, `max-tokens`, `temperature`, `log-requests`.

## Server

| Setting | What it does |
|---|---|
| `api-keys-file` | Several keys: a file with a line for each: name key [requests-per-minute=60] [requests-at-once=4] [admin]. |
| `requests-per-minute` | Limit for each key without its own (default: none) |
| `requests-at-once` | Limit for each key without its own (default: none) |
| `log-requests` | A line in the server's output when a request comes, every 10 seconds while it runs, and when it is done; never any of its text. Default: `true`. |

## How models run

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

## Memory

| Setting | What it does |
|---|---|
| `kv-cache-mb` | Memory for running conversations and those kept for their next turn (default: one model on a GPU: room for up to 3 of the longest; else 2048) |
| `prefix-cache-mb` | How much of it finished conversations may keep, so that their next turn is not read again; 0 = none (default: one model on a GPU: all of it; else 512) |
| `kv-ram-mb` | RAM for conversations that leave the GPU (default: up to 4096 if the model can sleep, on a CPU up to prefix-cache-mb, else 0) |
| `read-ahead` | Models that drop the thinking of earlier turns (gpt-oss, Qwen3): read the changed conversation while the user types, not after. Default: `true`. |
| `gpu-mb` | Several models: what those awake at once may take (default: all that is free) |
| `ram-reserve-mb` | With less RAM than this available, sleeping models move to files on disk, the longest unused first (default: a tenth of the RAM; 0 = never) |
| `turn` | Several busy models that do not fit together: seconds each holds the GPU while another waits. Default: `2`. |

## Speculative decoding

| Setting | What it does |
|---|---|
| `draft` | Who guesses the next tokens (speculative decoding, when it pays): ngram = copies from the text; the name or folder of a smaller model with the same tokenizer, or of an EAGLE-3 / P-EAGLE head (these copy too); none. Default: `ngram`. |
| `spec-k` | Most tokens guessed per round (default: ngram 15 on cuda, 8 on cpu; a draft model 7, 4) |
| `fixed-k` | Always guess spec-k tokens, instead of as many as pay. Default: `false`. |

## Replies, where a request does not say it itself

| Setting | What it does |
|---|---|
| `temperature` | How much chance decides the next token; 0 = always the likeliest (default: the model's own setting) |
| `top-k` | Choose among the k likeliest tokens; 0 = all (default: the model's own) |
| `top-p` | Choose among the likeliest tokens that together have this probability (default: the model's own) |
| `min-p` | Leave out tokens less likely than this share of the likeliest one (default: 0) |
| `repetition-penalty` | Above 1: tokens that were there already get less likely (default: the model's own) |
| `seed` | The same number gives the same random choices. |

## Which one counts

The strongest first: a model's own entry on the command line (`"Qwen/Qwen2.5-1.5B-Instruct,quant=q4"`), a flag, the file, the environment, Ember's default. In the file, a model's own entry wins over the top.

## Environment variables without a setting

| Variable | What it sets |
|---|---|
| `EMBER_API_KEY` | the API key, or several with commas ([keys](api.md#keys)) |
| `EMBER_CONFIG` | the file, as `--config` |
| `EMBER_MODEL` | the model when none is named |
| `EMBER_SLEEP_DIR` | where sleeping models write their files (default `~/.cache/ember`) |
| `HF_TOKEN`, `HF_HOME` | Hugging Face's own: the sign-in for gated models, and where models are kept without `models-dir` |
