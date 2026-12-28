"""The engine without a server: python examples/library.py [MODEL]"""
import sys

from ember import Engine, SamplingParams
from ember.loading.choose import choose
from ember.loading.hub import resolve

path, _ = resolve(sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M-Instruct")
c = choose(path)
print(c.why)
engine = Engine(path, device=c.device, dtype=c.dtype, quant=c.quant)

for chunk in engine.chat([{"role": "user", "content": "What is the capital of France?"}], SamplingParams(temperature=0, max_tokens=40)):
    print(chunk.text, end="", flush=True)
print(f"\n{chunk.stats.completion_tokens} tokens")
