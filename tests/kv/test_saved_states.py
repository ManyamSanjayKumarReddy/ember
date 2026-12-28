"""Step 123: the prefix cache of a model with a running state (Qwen3.5): it goes on only from saved places, and never gives another answer.

A tiny model with random weights and Qwen3.5's own tokenizer; what the cache gives is compared with an engine that has none.
On a GPU, or with EMBER_TEST_KERNELS=1 through Triton's interpreter, the same with our kernels, recorded steps and the pool of states.
Run:  python tests/kv/test_saved_states.py      (needs models/Qwen3.5-0.8B for its tokenizer; `python -m ember pull Qwen/Qwen3.5-0.8B`)
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

GPU = torch.cuda.is_available()
KERNELS = GPU or os.environ.get("EMBER_TEST_KERNELS") == "1"
if KERNELS and not GPU:
    os.environ["TRITON_INTERPRET"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember import Engine, SamplingParams  # noqa: E402
from ember.kv.state import RunState, places  # noqa: E402
from ember.model.config import ModelConfig  # noqa: E402
from ember.model.transformer import Transformer  # noqa: E402

if KERNELS and not GPU:
    Transformer.state_slots, Transformer.attention_kernel, Transformer.cuda_graphs = 8, "on", "on"

REAL = ROOT / "models/Qwen3.5-0.8B"
pytestmark = pytest.mark.skipif(not REAL.exists(), reason="needs models/Qwen3.5-0.8B (its tokenizer)")
d, H, KVH, D, LH, LD, F = 64, 4, 2, 16, 4, 16, 128
_dir = None


def tiny() -> str:
    global _dir
    if _dir is not None:
        return _dir.name
    _dir = tempfile.TemporaryDirectory()
    out = Path(_dir.name)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(REAL / f, out / f)
    c = json.loads((REAL / "config.json").read_text())
    c["text_config"].update(hidden_size=d, intermediate_size=F, num_hidden_layers=4, layer_types=(["linear_attention"] * 3 + ["full_attention"]),
                            num_attention_heads=H, num_key_value_heads=KVH, head_dim=D, linear_num_key_heads=LH, linear_num_value_heads=LH,
                            linear_key_head_dim=LD, linear_value_head_dim=LD)
    (out / "config.json").write_text(json.dumps(c))
    g = torch.Generator().manual_seed(5)
    r = lambda *s, k=0.3: torch.randn(*s, generator=g) * k          # noqa: E731
    w = {"embed_tokens.weight": r(c["text_config"]["vocab_size"], d), "norm.weight": r(d)}
    for i in range(4):
        p = f"layers.{i}."
        w |= {p + "input_layernorm.weight": r(d), p + "post_attention_layernorm.weight": r(d), p + "mlp.gate_proj.weight": r(F, d),
              p + "mlp.up_proj.weight": r(F, d), p + "mlp.down_proj.weight": r(d, F)}
        if i < 3:
            a, C = p + "linear_attn.", 3 * LH * LD
            w |= {a + "in_proj_qkv.weight": r(C, d), a + "in_proj_z.weight": r(LH * LD, d), a + "in_proj_a.weight": r(LH, d), a + "in_proj_b.weight": r(LH, d),
                  a + "conv1d.weight": r(C, 1, 4), a + "A_log": r(LH), a + "dt_bias": r(LH) - 3, a + "norm.weight": 1 + r(LD), a + "out_proj.weight": r(d, LH * LD)}
        else:
            a = p + "self_attn."
            w |= {a + "q_proj.weight": r(2 * H * D, d), a + "k_proj.weight": r(KVH * D, d), a + "v_proj.weight": r(KVH * D, d),
                  a + "o_proj.weight": r(d, H * D), a + "q_norm.weight": r(D), a + "k_norm.weight": r(D)}
    save_file({"model.language_model." + k: v.contiguous() for k, v in w.items()}, out / "model.safetensors")
    return _dir.name


def engine(states: int = 40, **kw) -> Engine:
    """With room for so many saved states."""
    mb = states * ModelConfig.from_dir(tiny()).state_bytes() / 2**20
    return Engine(tiny(), **{"prefix_cache_mb": 64, "kv_cache_mb": 64, "state_ram_mb": mb, "max_seq": 2048, "device": "cuda" if GPU else "cpu", **kw})


def run(eng, ids, n=12, stop=None):
    """Greedy: (new tokens, how many of the prompt's came from the cache, the finished sequence)."""
    seq = eng.new_sequence(ids, SamplingParams(temperature=0, max_tokens=n, ignore_eos=stop is None))
    if stop is not None:
        seq.stop_ids = {stop}
    eng.submit(seq)
    while eng.has_work():
        eng.step()
    return seq.history[len(ids):], seq.stats.cached_tokens, seq


class Talk:
    """An agent's conversation as token numbers, so that random replies come back exactly."""

    def __init__(self, eng, system="You write code. " * 30, first="Fix the bug."):
        self.t = lambda s: eng.tokenizer.encode(s, add_special_tokens=False)
        self.ids = self.t(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{first}<|im_end|>\n")

    def prompt(self):
        return self.ids + self.t("<|im_start|>assistant\n<think>\n")

    def say(self, reply, then):
        self.ids = self.prompt() + reply + self.t(then)

    def tool(self, reply, result):
        self.say(reply, f"<|im_end|>\n<|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n")


def test_places():
    eng = engine()
    t = Talk(eng)
    system, asked = [i for i, x in enumerate(t.prompt()) if x == eng._marks[0]][1:]
    assert places(t.prompt(), *eng._marks) == [system, asked]
    t.tool([5, 6, 7], "ok")
    now = places(t.prompt(), *eng._marks)
    assert now == [system, asked, len(t.ids)], "a tool's result is not something the person wrote"
    assert places(list(range(100)), None, None, None) == [96] and places([1, 2], None, None, None) == []


def test_tool_loop_reads_only_what_is_new():
    eng, ref = engine(), engine(prefix_cache_mb=0)
    t, before = Talk(eng), 0
    for step in range(6):
        p = t.prompt()
        got, cached, _ = run(eng, p)
        assert got == run(ref, p)[0], step
        assert cached == before, (step, cached, before)         # all that the last request had computed
        before = len(p) + len(got) - 1                          # (the last token was never read)
        t.tool(got, f"line {step} " * 20)


def test_stop_token_read_ahead():
    """The step launched ahead has read the stop token: the saved state is the one after it, and fits the next prompt."""
    eng, ref = engine(), engine(prefix_cache_mb=0)
    t = Talk(eng)
    free = run(ref, t.prompt())[0]
    stop = next(x for i, x in enumerate(free) if i >= 3 and x not in free[:i])
    n = free.index(stop)
    got, _, seq = run(eng, t.prompt(), stop=stop)
    assert got == free[:n] and len(eng.prefix_cache.last_tokens) in (len(seq.history), len(seq.history) + 1)
    follow = t.prompt() + got + [stop] + t.t("\n<|im_start|>user\nGo on.<|im_end|>\n<|im_start|>assistant\n")
    out, cached, _ = run(eng, follow)
    assert cached == len(eng.prefix_cache.last_tokens) or cached >= len(seq.history)
    assert out == run(ref, follow)[0]


def test_thinking_dropped_retry_and_new_talk():
    eng, ref = engine(), engine(prefix_cache_mb=0)
    t = Talk(eng)
    system = places(t.prompt(), *eng._marks)[0]
    asked, start = len(t.ids), list(t.ids)
    for k in range(3):
        t.tool(run(eng, t.prompt())[0], f"result {k}")
    # the person writes again: the template takes the thinking out of everything after their last message
    p = start + t.t("<|im_start|>assistant\nDone.<|im_end|>\n<|im_start|>user\nThanks, and now the tests.<|im_end|>\n<|im_start|>assistant\n<think>\n")
    got, cached, _ = run(eng, p)
    assert cached == asked and got == run(ref, p)[0]
    # another conversation of the same agent: the instructions are known
    other = Talk(eng, first="Write a README.")
    got, cached, seq = run(eng, other.prompt())
    assert cached == system and got == run(ref, other.prompt())[0]
    # nothing saved before the change: read again, and the statistics say why
    cut = start[:system - 40] + t.t(" And be brief.") + start[system - 40:] + t.t("<|im_start|>assistant\n")
    got, cached, seq = run(eng, cut)
    assert cached == 0 and seq.stats.no_state >= system - 41 and got == run(ref, cut)[0]


def test_compaction():
    """An agent's history gets too long: it asks for a summary of all of it, and goes on with its instructions and the summary."""
    eng, ref = engine(), engine(prefix_cache_mb=0)
    t = Talk(eng)
    system = places(t.prompt(), *eng._marks)[0]
    for k in range(4):
        p = t.prompt()
        got = run(eng, p)[0]
        t.tool(got, f"result {k} " * 10)
    t.ids += t.t("<|im_start|>user\nSummarize the work so far.<|im_end|>\n")
    summary, cached, _ = run(eng, t.prompt())
    assert cached == len(p) + len(got) - 1 and summary == run(ref, t.prompt())[0], "the request for the summary reads only what is new"
    new = Talk(eng, first="So far: ")
    new.ids = new.ids[:-2] + summary + new.t("<|im_end|>\n")
    before = system
    for k in range(3):
        p = new.prompt()
        got, cached, _ = run(eng, p)
        assert cached == before and got == run(ref, p)[0], (k, cached, before)
        before = len(p) + len(got) - 1
        new.tool(got, f"after {k}")


def test_two_agents_in_turns_with_little_room():
    """Room for nine states; each agent needs four. The spent ones go, so neither pushes the other out."""
    eng, ref = engine(states=9), engine(prefix_cache_mb=0)
    talks, before = [Talk(eng, first="A"), Talk(eng, system="You review code. " * 25, first="B")], [0, 0]
    for step in range(8):
        for i, t in enumerate(talks):
            p = t.prompt()
            got, cached, _ = run(eng, p)
            assert got == run(ref, p)[0]
            assert cached == before[i], (step, i, cached, before[i])
            before[i] = len(p) + len(got) - 1
            t.tool(got, f"step {step}")
    s = eng.prefix_cache.states
    assert s.saves > 20 and len(s.kept) <= 9 and s.nbytes() <= s.max_bytes


def test_one_waits_while_the_other_works():
    """The first agent waits for its person during ten steps of the second (over 20 new states, room for nine): it still goes on where it was."""
    eng, ref = engine(states=9), engine(prefix_cache_mb=0)
    a, b = Talk(eng, first="A"), Talk(eng, system="You review code. " * 25, first="B")
    got = run(eng, a.prompt())[0]
    known = len(a.prompt()) + len(got) - 1
    for step in range(10):
        b.tool(run(eng, b.prompt())[0], f"step {step}")
    a.tool(got, "yes, do it")
    out, cached, _ = run(eng, a.prompt())
    assert cached == known and out == run(ref, a.prompt())[0]


def test_at_once_and_cancelled():
    eng, ref = engine(), engine(prefix_cache_mb=0)
    prompts = [Talk(eng, first=f"Task {i}: " + "x " * 40 * i).prompt() for i in range(5)]
    want = [run(ref, p)[0] for p in prompts]
    seqs = [eng.new_sequence(p, SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)) for p in prompts]
    gone = eng.new_sequence(prompts[0] + [7] * 300, SamplingParams(temperature=0, max_tokens=50, ignore_eos=True))
    for s in seqs + [gone]:
        eng.submit(s)
    for _ in range(6):
        eng.step()
    gone.cancelled = True
    while eng.has_work():
        eng.step()
    assert [s.history[len(p):] for s, p in zip(seqs, prompts)] == want
    p = prompts[0] + [7] * 300
    assert run(eng, p)[0] == run(ref, p)[0]
    pool = eng.model.kv_pool()
    spare = 1 if KERNELS else 0                                 # recorded steps keep one block
    assert pool.n_free == pool.n_blocks - spare and sum(pool.refs) == spare


def test_kv_gone_or_in_ram_and_pause():
    ref = engine(prefix_cache_mb=0)
    small = dict(kv_cache_mb=ref.model.kv_block_bytes() * 36 / 2**20)             # room for 576 tokens
    if KERNELS:
        small["kv_cache_mb"] += 2 * ref.cfg.state_bytes() / 2**20       # the pool of states is taken out of it
        small["max_batch"] = 1
    for ram in (0, 32):
        eng = engine(kv_ram_mb=ram, **small)
        a, b = Talk(eng, first="A"), Talk(eng, system="Something else entirely. " * 120, first="B")
        got = run(eng, a.prompt())[0]
        known = len(a.prompt()) + len(got) - 1
        run(eng, b.prompt())                                    # takes most of the pool
        a.tool(got, "ok")
        out, cached, _ = run(eng, a.prompt())
        assert out == run(ref, a.prompt())[0]
        assert cached == known if ram else cached < known, (ram, cached, known)
    eng = engine()
    p = a.prompt()
    seq = eng.new_sequence(p, SamplingParams(temperature=0, max_tokens=12, ignore_eos=True))
    eng.submit(seq)
    for _ in range(9):
        eng.step()
    eng.pause()
    while eng.has_work():
        eng.step()
    assert seq.history[len(p):] == run(ref, p)[0]


def test_model_sleeps():
    """Asleep and awake again, also from files: the conversation goes on without reading it again."""
    eng, ref = engine(sleepable=True, kv_ram_mb=32), engine(prefix_cache_mb=0)
    t = Talk(eng)
    for deep in (False, True):
        p = t.prompt()
        got = run(eng, p)[0]
        eng.sleep()
        if deep:
            eng.deepen()
        t.tool(got, "ok")
        out, cached, _ = run(eng, t.prompt())
        assert cached == len(p) + len(got) - 1 and out == run(ref, t.prompt())[0]


def test_state_copy_is_apart():
    cfg = ModelConfig.from_dir(tiny())
    s = RunState.empty(cfg, torch.float32, "cpu")
    s.length = 3
    c = s.copy()
    s.S += 1
    assert c.S.abs().sum() == 0 and c.length == 3 and s.nbytes == cfg.state_bytes()
    s.length = -1
    with pytest.raises(ValueError):
        s.copy()
    with pytest.raises(ValueError, match="draft"):
        Engine(tiny(), draft=tiny())


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
