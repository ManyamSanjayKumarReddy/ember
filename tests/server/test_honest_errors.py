"""Step 119b: what the server cannot do gets an error; replies without a limit; going on with a reply that was cut."""
from pathlib import Path

MODEL = str(Path(__file__).resolve().parents[2] / "models/Qwen2.5-0.5B-Instruct")
ASK = [{"role": "user", "content": "Count from 1 to 30, separated by commas."}]
TOOL = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}}


def test_with_a_server():
    from fastapi.testclient import TestClient

    from ember import Engine
    from ember.server.app import create_app
    with TestClient(create_app(Engine(MODEL, kv_cache_mb=64, max_seq=512, sleepable=True))) as c:
        for part in (refused, runs, too_long, no_limit, go_on):
            part(c)


def chat(c, messages=ASK, **more):
    return c.post("/v1/chat/completions", json={"messages": messages, "temperature": 0, "max_tokens": 4, **more})


CANNOT = [
    ({"tools": [TOOL], "tool_choice": "required"}, "tool_choice"),
    ({"tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "weather"}}, "stream": True}, "tool_choice"),
    ({"functions": [TOOL["function"]]}, "old form of tools"),
    ({"response_format": {"type": "json_object"}}, "structured output"),
    ({"n": 2}, "n above 1"),
    ({"logprobs": True}, "logprobs"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "pictures"),
]


def refused(client):
    for more, word in CANNOT:
        r = chat(client, **more)
        assert r.status_code == 400 and word in r.json()["error"]["message"] and r.json()["error"]["code"] == "unsupported_parameter"


def runs(client):
    r = chat(client, messages=[*ASK, {"role": "tool", "tool_call_id": "a", "content": "sunny"}])
    assert r.status_code == 400 and "no message before it" in r.json()["error"]["message"]
    r = chat(client, tools=[], tool_choice="auto", n=1, logprobs=False, response_format={"type": "text"},
             messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}])
    assert r.status_code == 200
    assert chat(client, tools=[TOOL], tool_choice="none").status_code == 200
    assert client.post("/v1/completions", json={"prompt": "a", "max_tokens": 2, "logprobs": 1}).status_code == 400


def too_long(client):
    r = chat(client, [{"role": "user", "content": "word " * 600}])
    e = r.json()["error"]
    assert r.status_code == 400 and e["code"] == "context_length_exceeded" and "--max-seq" in e["message"] and "512" in e["message"]


def test_more_than_all_the_memory_for_conversations():
    """It is refused, and the server goes on: the worker once died of it."""
    from fastapi.testclient import TestClient

    from ember import Engine
    from ember.server.app import create_app
    with TestClient(create_app(Engine(MODEL, kv_cache_mb=8, max_seq=4096, sleepable=True))) as c:
        r = chat(c, max_tokens=4000)
        assert r.status_code == 400 and "--kv-cache-mb" in r.json()["error"]["message"]
        assert "--kv-cache-mb" in chat(c, max_tokens=4000, stream=True).text
        assert chat(c).status_code == 200


def no_limit(client):
    assert chat(client, max_tokens=-2).status_code == 400
    r = chat(client, max_tokens=-1, ignore_eos=True).json()
    assert r["choices"][0]["finish_reason"] == "length" and r["usage"]["total_tokens"] == 512
    r = chat(client, [{"role": "user", "content": "Say only: yes"}], max_tokens=-1).json()
    assert r["choices"][0]["finish_reason"] == "stop"


def go_on(client):
    whole = chat(client, max_tokens=40).json()["choices"][0]["message"]["content"]
    first = chat(client, max_tokens=15).json()["choices"][0]["message"]["content"]
    r = chat(client, [*ASK, {"role": "assistant", "content": first}], max_tokens=25, continue_final_message=True).json()
    assert first + r["choices"][0]["message"]["content"] == whole
    assert r["usage"]["prompt_tokens_details"]["cached_tokens"] >= r["usage"]["prompt_tokens"] - 2
    assert chat(client, continue_final_message=True).status_code == 400          # the last message is the user's


def test_a_model_without_calls():
    """SmolLM2 has no form for calls: a clear error, not an answer that ignores them."""
    from ember.server.requests import ChatBody, refuse_missing
    from ember.server.app import HTTPException
    from ember.model.tokenizer import Tokenizer
    form = Tokenizer(Path(MODEL).with_name("SmolLM2-135M-Instruct")).tool_form
    assert form is None
    for body in (ChatBody(messages=ASK, tools=[TOOL]), ChatBody(messages=[{"role": "tool", "content": "x"}])):
        try:
            refuse_missing(body, form)
        except HTTPException as e:
            assert "Qwen2.5" in e.detail
        else:
            raise AssertionError
    refuse_missing(ChatBody(messages=ASK, tools=[TOOL], tool_choice="none"), form)


def test_share_of_the_pool():
    """One request without a limit does not reserve the whole pool."""
    from ember import Engine, SamplingParams
    eng = Engine(MODEL, kv_cache_mb=64, max_seq=32768)
    seq = eng.new_sequence([1, 2, 3], SamplingParams(max_tokens=-1))
    eng.submit(seq)
    pool = eng.model.kv_pool()
    assert seq.max_new == max(512, pool.n_blocks * 16 // 4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
