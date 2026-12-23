"""A chat in the terminal, over the API. pip install openai"""
import os

from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ.get("EMBER_API_KEY", "none"))
model = client.models.list().data[0].id
messages = []
while True:
    try:
        messages.append({"role": "user", "content": input("you> ")})
    except (EOFError, KeyboardInterrupt):
        break
    reply = ""
    for chunk in client.chat.completions.create(model=model, messages=messages, stream=True):
        text = chunk.choices[0].delta.content or ""
        reply += text
        print(text, end="", flush=True)
    print()
    messages.append({"role": "assistant", "content": reply})
