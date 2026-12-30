# Ember

**Run coding agents on your own GPU. Know why when something goes wrong.** Ember runs open models on your NVIDIA GPU, for agents, your own apps, or a chat. It reads only what is new in a long conversation, and tells you why when something is slow.

```bash
curl -fsSL https://ember.theskilledguru.com/install.sh | sh
ember serve openai/gpt-oss-20b -d
```

`ember chat` talks to it in the terminal. Or open <http://localhost:8000>, or use `http://localhost:8000/v1` like OpenAI's API. This model needs a card with 24 GB, where [Qwen3.6-27B](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/agents.md#which-model) runs too, more slowly; [smaller ones, and machines without a GPU](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/quickstart.md) work too. The installer needs no Python environment; [`pip install ember-llm`](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/quickstart.md#other-ways-to-install) works as well.

## Connect a coding agent

```bash
ember connect opencode      # in your project: writes OpenCode's settings
opencode
```

Agents need room for long conversations: [how to start Ember for them, and how to connect others](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/agents.md).

## What it does

- **Long conversations stay quick.** An agent sends everything again at every step. In one coding task of 12 steps that was 86,208 tokens; Ember had to read 7,644.
- **It says why it was slow.** Every reply reports where its time went, and which change in the prompt made Ember read it again.
- **Tool calls do not get lost.** A call that is not valid comes back as text with the reason, never as an empty answer. For Qwen2.5, Qwen3, Qwen3.5 to 3.8 and gpt-oss.
- **Many users at once,** with 4-bit weights and [speculative decoding](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/concepts.md#stage-6-speculative-decoding).
- **Several models on one GPU.** One that is not used sleeps in RAM; a 7B is back in half a second, with its conversations.
- **Small enough to read.** About 18,000 lines of Python, Rust, C++ and CUDA, written from scratch on top of PyTorch.

**Models:** gpt-oss-20b, Qwen3.5 to 3.8 (text), Qwen3, Qwen2.5, Qwen2, Llama 2 and 3, Mistral, SmolLM, Qwen3-MoE, Granite-MoE. [How each was checked](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/models.md).

**Not there yet:** structured output, pictures, several GPUs, AMD GPUs, Windows and macOS.

## Speed

Tokens per second for all users together, on one NVIDIA L4. Both servers took turns on the same card.

| | Users | Ember | vLLM 0.35 |
|---|---|---|---|
| Qwen2.5-1.5B, 4 bit | 32 | **3,621** | 3,408 |
| | 128 | 5,115 | **5,216** |
| gpt-oss-20b | 1 | **62.6** | 60.0 |
| | 32 | **680** | 665 |
| Qwen2.5-7B, 4 bit | 32 | 1,292 | **1,413** |

For a large service on many GPUs, use vLLM. [All results, where Ember loses, and how to repeat them](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/benchmarks/README.md).

## Documentation

| Start | Use | Look up |
|---|---|---|
| [Quickstart](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/quickstart.md) | [Coding agents](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/agents.md) | [Configuration](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/configuration.md) |
| [Models](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/models.md) | [Chat and your own apps](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/apps.md) | [API](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/api.md) |
| [Memory](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/memory.md) | [Docker](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/docker.md) | [Troubleshooting](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/troubleshooting.md) |
| | [Examples](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/examples/README.md) | |

To understand it: [how it works](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/how-it-works.md), [every concept from the basics](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/concepts.md), and [the book](https://ember.theskilledguru.com/read).

## Work on it

```bash
git clone https://github.com/ManyamSanjayKumarReddy/ember && cd ember
python3 -m venv env && . env/bin/activate
pip install -e ".[dev]"                        # compiles the Rust kernels: https://rustup.rs
python -m pytest tests/cli/test_settings.py    # one file at a time; many need models/SmolLM2-135M-Instruct
```

| Folder | What is in it |
|---|---|
| `ember/` | the engine, [one folder per job](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/docs/how-it-works.md#the-folders) |
| `rust/` | the CPU's kernels |
| `tests/` | the same folders as `ember/` |
| `docs/`, `examples/`, `benchmarks/` | guides, small programs, measurements |
| `docker/`, `scripts/` | the images, the installer, and `build_wheel.sh`, which makes the wheel |

## License

[Apache 2.0](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/LICENSE). [NOTICE](https://github.com/ManyamSanjayKumarReddy/ember/blob/main/NOTICE) says whose work Ember builds on.
