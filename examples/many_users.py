"""Twenty questions at once. The server computes them together, which is faster than one after the other. pip install openai"""
import asyncio
import os
import time

from openai import AsyncOpenAI

client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key=os.environ.get("EMBER_API_KEY", "none"))


async def ask(model: str, city: str) -> int:
    r = await client.chat.completions.create(model=model, max_tokens=60, messages=[{"role": "user", "content": f"One sentence about the city of {city}."}])
    print(f"{city}: {r.choices[0].message.content.strip()}")
    return r.usage.completion_tokens


async def main():
    model = (await client.models.list()).data[0].id
    cities = "Paris Rome Tokyo Delhi Cairo Lima Oslo Quito Seoul Accra Dhaka Hanoi Kyiv Riga Sofia Tunis Doha Bern Baku Minsk".split()
    t = time.perf_counter()
    tokens = sum(await asyncio.gather(*(ask(model, c) for c in cities)))
    print(f"\n{tokens} tokens in {time.perf_counter() - t:.1f} s")

asyncio.run(main())
