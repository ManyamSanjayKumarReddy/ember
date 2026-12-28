"""Step 71: batched sampling gives exactly the per-sequence sampler's distributions and tokens.

    python tests/engine/test_batch_sampler.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ember.engine.batch_sampler import SeenTokens, _penalized, distributions, sample  # noqa: E402
from ember.engine.sampler import Sampler, SamplingParams  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
V = 5000

ROWS = [
    SamplingParams(temperature=0),                                                  # greedy
    SamplingParams(temperature=0, repetition_penalty=1.3),                          # greedy + penalty
    SamplingParams(temperature=0.7),                                                # plain sampling
    SamplingParams(temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.05),  # Qwen's defaults
    SamplingParams(temperature=1.2, top_p=0.5),                                     # top-p alone (full sort)
    SamplingParams(temperature=0.9, min_p=0.05),                                    # min-p alone
    SamplingParams(temperature=0.6, top_k=7, min_p=0.1, repetition_penalty=0.9),    # penalty < 1
    SamplingParams(temperature=1.0, top_k=V + 10),                                  # top-k larger than V: off
]


def case(seed=0, B=None):
    g = torch.Generator().manual_seed(seed)
    params = ROWS if B is None else [ROWS[i % len(ROWS)] for i in range(B)]
    logits = torch.randn(len(params), V, generator=g) * 4
    hists = [torch.randint(0, V, (int(torch.randint(1, 300, (1,), generator=g)),), generator=g).tolist()
             for _ in params]
    return logits, params, hists


def seen_rows(hists, device):
    s = SeenTokens(len(hists), V, torch.device(device))
    slots = [s.take() for _ in hists]
    s.update(slots, hists, [0] * len(hists))
    return s.mask[torch.tensor(slots, device=device)]


def test_distributions_match():
    for seed in range(3):
        logits, params, hists = case(seed)
        ref = torch.stack([Sampler(p).distribution(logits[i], hists[i]) for i, p in enumerate(params)])
        for mixed in (False, True):
            ps = params
            if mixed:      # every row with top-k: the candidates-only path
                ps = [SamplingParams(**{**p.__dict__, "top_k": p.top_k if 0 < p.top_k < V else 50}) for p in params]
                ref_m = torch.stack([Sampler(p).distribution(logits[i], hists[i]) for i, p in enumerate(ps)])
            got = distributions(logits.to(DEV), ps, seen_rows(hists, DEV)).cpu()
            err = (got - (ref_m if mixed else ref)).abs().max().item()
            print(f"  seed {seed} {'all rows top-k' if mixed else 'mixed rows   '}: max |prob diff| {err:.2e}")
            assert err <= 1e-6, err


def test_greedy_tokens_and_valid_draws():
    logits, params, hists = case(5, B=64)
    seen = seen_rows(hists, DEV)
    gen = torch.Generator(device=DEV).manual_seed(1)
    toks = sample(logits.to(DEV), params, seen, gen)
    probs = distributions(logits.to(DEV), params, seen).cpu()
    for i, (t, p) in enumerate(zip(toks, params)):
        if p.temperature <= 0:
            assert t == Sampler(p)(logits[i], hists[i]), i
        assert probs[i, t] > 0, (i, t)      # every drawn token is possible
    print(f"  64 rows: greedy tokens identical to Sampler, every sampled token has probability > 0")


def test_seeded_rows_reproducible():
    logits, _, hists = case(7, B=4)
    params = [SamplingParams(temperature=0.8, top_p=0.9, seed=123 + i) for i in range(4)]
    a = sample(logits.to(DEV), params, None, None, [Sampler(p) for p in params], hists)
    b = [Sampler(p)(logits[i], hists[i]) for i, p in enumerate(params)]
    assert a == b, (a, b)
    print(f"  seeded rows: same tokens as Sampler with the same seeds {a}")


def test_seen_tokens_incremental():
    s = SeenTokens(3, V, torch.device(DEV))
    slots = [s.take(), s.take()]
    hists = [[1, 2, 3], [4]]
    done = s.update(slots, hists, [0, 0])
    hists[0].append(9)
    done = s.update(slots, hists, done)
    assert done == [4, 1]
    m = s.mask.cpu()
    assert m[slots[0]].nonzero().flatten().tolist() == [1, 2, 3, 9]
    assert m[slots[1]].nonzero().flatten().tolist() == [4]
    s.give_back(slots[0])
    again = s.take()
    assert again == slots[0] and not s.mask[again].any()
    print("  seen tokens: incremental updates, reused slots start empty")


def test_engine_matches_per_sequence_sampler():
    """The engine, sampling a step's sequences together (penalty 1.3, greedy, plus one seeded sampled request), gives
    the same tokens as the model + the per-sequence Sampler one request at a time."""
    import os
    from ember import Engine
    model = Path(os.environ.get("SMOLLM", Path(__file__).resolve().parents[2] / "models/SmolLM2-135M-Instruct"))
    if not model.exists():
        print("  (skipped: no SmolLM2-135M)")
        return
    eng = Engine(str(model), dtype="float32", quant="none", prefix_cache_mb=0, max_batch=4, device=DEV)
    qs = ["List three colors.", "Count from one to ten.", "Name a fruit.", "Say hello twice."]
    params = [SamplingParams(temperature=0, repetition_penalty=1.3, max_tokens=24)] * 3 + \
             [SamplingParams(temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.1, seed=7, max_tokens=24)]
    prompts = [eng.tokenizer.encode_chat([{"role": "user", "content": q}]) for q in qs]
    seqs = [eng.new_sequence(pr, pa) for pr, pa in zip(prompts, params)]
    for sq in seqs:
        eng.submit(sq)
    while not all(sq.done for sq in seqs):
        eng.step()
    for pr, pa, sq in zip(prompts, params, seqs):
        m, smp, hist = eng.model, Sampler(pa), list(pr)
        cache = m.new_cache()
        logits = m.forward(torch.tensor(pr), cache, 0)
        for _ in range(pa.max_tokens):
            t = smp(logits[-1].float().cpu(), hist)
            if t in eng.stop_ids:
                break
            hist.append(t)
            logits = m.forward(torch.tensor([t]), cache, len(hist) - 1)
        assert sq.history == hist, (sq.history[len(pr):], hist[len(pr):])
    print(f"  4 requests together = model + Sampler alone, token for token "
          f"({sum(len(sq.history) - len(pr) for sq, pr in zip(seqs, prompts))} tokens)")


def test_penalty_kernel_exact():
    """Step 86c: the Triton penalty (GPU) gives bit-identical results to the torch arithmetic, with the mask's rows
    gathered or named by slot, in float32 and bfloat16, at the real vocabulary size."""
    if DEV != "cuda":
        print("  (no GPU: the Triton penalty is not used on the CPU)")
        return
    import ember.engine.batch_sampler as bs
    g = torch.Generator(device="cuda").manual_seed(3)
    Vr, B, slots_n = 151936, 37, 64
    mask = torch.rand(slots_n, Vr, device="cuda", generator=g) < 0.003
    slots = torch.randperm(slots_n, device="cuda", generator=g)[:B]
    for dt in (torch.float32, torch.bfloat16):
        x = (torch.randn(B, Vr, device="cuda", generator=g) * 5).to(dt)
        pen = torch.tensor([[1.0, 1.1, 0.9, 1.3][i % 4] for i in range(B)], device="cuda", dtype=dt)
        p = pen[:, None]
        rows = mask[slots]
        ref = torch.where(rows & (pen != 1.0)[:, None], torch.where(x > 0, x / p, x * p), x)
        got_rows = bs._penalized_gpu(x, pen, mask, slots)
        got_gath = bs._penalized_gpu(x, pen, rows.contiguous(), None)
        assert torch.equal(got_rows, ref) and torch.equal(got_gath, ref), dt
        assert torch.equal(_penalized(x, pen, mask, slots), ref)
    print(f"  Triton penalty: bit-identical to torch ({B} rows x {Vr}, float32 and bfloat16, by slot and gathered)")


def test_fused_greedy_same_tokens():
    """Step 88: the fused greedy kernel (bf16 rows of a wider buffer, like the decode graph's output; ties; penalty by
    slot) gives exactly the tokens of the float32 path: penalize, then argmax."""
    if DEV != "cuda":
        print("  (no GPU: the fused greedy kernel is not used on the CPU)")
        return
    from ember.gpu.penalty import greedy, penalize
    g = torch.Generator(device="cuda").manual_seed(5)
    Vr, B = 151936, 128
    buf = (torch.randn(160, Vr, device="cuda", generator=g) * 3).to(torch.bfloat16)
    buf[3, 1000] = buf[3, 70000] = 40.0                 # a tie: the first index wins, as torch.argmax
    x = buf[:B]                                          # rows strided by the buffer, as the graph's
    mask = torch.rand(B + 9, Vr, device="cuda", generator=g) < 0.003
    rows = torch.randperm(B + 9, device="cuda", generator=g)[:B]
    pen = torch.tensor([[1.0, 1.1, 0.9, 1.3][i % 4] for i in range(B)], device="cuda")
    for p_, m_, r_ in ((None, None, None), (pen, mask, rows)):
        f32 = x.float()
        ref = (f32 if p_ is None else penalize(f32.contiguous(), p_, m_, r_)).argmax(-1)
        got = greedy(x, p_, m_, r_)
        assert torch.equal(got, ref), (got != ref).sum()
        got32 = greedy(f32, p_, m_, r_)
        assert torch.equal(got32, ref)
    assert int(greedy(x)[3]) == 1000
    params = [SamplingParams(temperature=0, repetition_penalty=1.1) for _ in range(B)]
    assert sample(x, params, mask, to_host=True, seen_rows=rows) == \
        penalize(x.float().contiguous(), torch.full((B,), 1.1, device="cuda"), mask, rows).argmax(-1).tolist()
    print(f"  fused greedy: same tokens as penalize + argmax ({B} rows x {Vr}, bf16 strided and float32, ties)")


if __name__ == "__main__":
    print(f"device: {DEV}")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(f"--- {name}")
            fn()
    print("OK")
