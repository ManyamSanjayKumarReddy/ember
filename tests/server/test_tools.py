"""Step 120a: tool calling. What goes into the templates (against transformers' own rendering), what comes out of the decoders for good and
broken calls, and a server with a real model. GPT_OSS and QWEN3: folders with at least the tokenizers of those models."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ember.engine.batch import Sequence  # noqa: E402
from ember.engine.sampler import SamplingParams  # noqa: E402
from ember.model.tokenizer import Tokenizer  # noqa: E402


def cached(name):
    found = sorted((Path.home() / ".cache/huggingface/hub" / ("models--" + name.replace("/", "--")) / "snapshots").glob("*"))
    return found[-1] if found else None


QWEN = ROOT / "models/Qwen2.5-0.5B-Instruct"
QWEN35 = ROOT / "models/Qwen3.5-0.8B"
QWEN3 = Path(os.environ["QWEN3"]) if "QWEN3" in os.environ else cached("Qwen/Qwen3-0.6B")
GPT_OSS = Path(os.environ["GPT_OSS"]) if "GPT_OSS" in os.environ else cached("openai/gpt-oss-20b")

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Reads a file. Returns <lines> & their numbers, für alle",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "the file"}, "first": {"type": "integer"}},
                   "required": ["path"]}}}]
CALLED = [
    {"role": "system", "content": "You help."}, {"role": "user", "content": "What is in a.py?"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "read_file", "arguments": "{\"path\": \"a.py\", \"first\": 1}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "1: print('<ü>')"}]


def play(folder, text, tools=("read_file",), reason_cut=False, ask="hi", types=None, **more):
    """The model writes `text`; what comes out? -> (content, thinking, calls, problem, finish reason)"""
    tk = Tokenizer(folder)
    prompt = tk.encode_chat([{"role": "user", "content": ask}], **more)
    ids = tk.encode(text, add_special_tokens=False)
    end = tk.token_id("<|call|>") if tk.tool_form == "harmony" else tk.token_id("<|im_end|>")
    stops = {i for i in (end, tk.token_id("<|return|>")) if i is not None}
    seq = Sequence(prompt, SamplingParams(max_tokens=len([i for i in ids if i not in stops]) if reason_cut else 9999, tools=tools, tool_types=types),
                   tokenizer=tk, stop_ids=stops, max_seq=20000)
    for i in [*ids, *([] if reason_cut else [end])]:
        if seq.done:
            break
        seq.take(i)
    out = seq.drain()
    return ("".join(c.text for c in out), "".join(c.thinking for c in out), [(c.name, json.loads(c.arguments)) for x in out for c in x.calls],
            out[-1].problem, out[-1].finish_reason)


def test_templates():
    """The same prompt as transformers makes, with tools, a call and its result."""
    from transformers import AutoTokenizer
    for folder in (QWEN, QWEN3, QWEN35, GPT_OSS):
        if folder is None or not folder.exists():
            continue
        theirs = json.loads(json.dumps(CALLED))
        theirs[2]["tool_calls"][0]["function"]["arguments"] = {"path": "a.py", "first": 1}
        want = AutoTokenizer.from_pretrained(folder).apply_chat_template(theirs, tools=TOOLS, add_generation_prompt=True, tokenize=False)
        got = Tokenizer(folder).apply_chat_template(CALLED, tools=TOOLS)
        assert got == want, f"{folder}\n{got}\n---\n{want}"


def test_family_templates():
    """Qwen3.6's and 3.8's templates (with transformers' {% generation %} marks): the same prompt as transformers, and it goes on like the last one.
    QWEN_TEMPLATES: a folder with a folder per model, each with its tokenizer and template."""
    from transformers import AutoTokenizer
    root = Path(os.environ.get("QWEN_TEMPLATES", Path.home() / ".cache/ember-dev/tpl"))
    for folder in sorted(root.glob("Qwen3*")) if root.exists() else ():
        tk, theirs = Tokenizer(folder), AutoTokenizer.from_pretrained(folder)
        assert tk.tool_form == "function"
        chat = json.loads(json.dumps(CALLED))
        chat[2]["tool_calls"][0]["function"]["arguments"] = {"path": "a.py", "first": 1}
        chat[2]["reasoning_content"] = "I look."
        for more in ({}, {"enable_thinking": False}, {"preserve_thinking": True}):
            for n in (2, 4):
                want = theirs.apply_chat_template(chat[:n], tools=TOOLS, add_generation_prompt=True, tokenize=False, **more)
                assert tk.apply_chat_template(chat[:n], tools=TOOLS, **more) == want, (folder.name, more, n)
        reply = "I look.\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=first>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>"
        first = tk.encode_chat(chat[:2], tools=TOOLS, enable_thinking=True) + tk.encode(reply, add_special_tokens=False)
        assert tk.encode_chat(chat, tools=TOOLS, enable_thinking=True)[:len(first)] == first, folder.name
        print(folder.name, "ok")


def test_messages():
    tk = Tokenizer(QWEN)
    assert "Be brief" in tk.apply_chat_template([{"role": "developer", "content": "Be brief"}, {"role": "user", "content": "x"}])
    bad = [
        ([{"role": "critic", "content": "x"}], "role 'critic'"),
        ([*CALLED[:3], {**CALLED[3], "tool_call_id": "zz"}], "'zz'"),
        ([CALLED[1], CALLED[3]], "no message before it"),
    ]
    for messages, words in bad:
        try:
            tk.apply_chat_template(messages, tools=TOOLS)
        except ValueError as e:
            assert words in str(e), e
        else:
            raise AssertionError(words)
    for arguments in ('{"path": "a.py", "content": "one', "[1]"):       # Step 127: a cut-off call does not end the conversation
        cut = [*CALLED[:2], {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": arguments}}]},
               {"role": "tool", "tool_call_id": "a", "content": "Error: not valid JSON"}]
        for t in [tk] + ([Tokenizer(GPT_OSS)] if GPT_OSS else []):
            text = t.apply_chat_template(cut, tools=TOOLS)
            assert "unreadable_arguments" in text and "Error: not valid JSON" in text, text
    if GPT_OSS:             # two calls in one message, both results after it; thinking and text beside a call; a late system message
        two = [*CALLED[:2], {"role": "assistant", "content": "I look.", "reasoning_content": "Two files.", "tool_calls": [
            {"id": "1", "function": {"name": "read_file", "arguments": "{\"path\": \"A\"}"}},
            {"id": "2", "function": {"name": "read_file", "arguments": "{\"path\": \"B\"}"}}]},
            {"role": "tool", "tool_call_id": "2", "content": "is B"}, {"role": "tool", "tool_call_id": "1", "content": "is A"},
            {"role": "system", "content": "LATE"}]
        text = Tokenizer(GPT_OSS).apply_chat_template(two, tools=TOOLS)
        places = [text.index(w) for w in ("Two files.", "I look.", '"path": "A"', "is A", '"path": "B"', "is B", "LATE")]
        assert places == sorted(places), text


def test_tags():
    good = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'
    call = ("read_file", {"path": "a.py"})
    assert play(QWEN, good) == ("", "", [call], None, "stop")
    assert play(QWEN, "I will look.\n" + good + "\n" + good) == ("I will look.", "", [call, call], None, "stop")
    assert play(QWEN, good.replace("\n</tool_call>", "")) == ("", "", [call], None, "stop")                    # no end mark
    assert play(QWEN, good.replace("a.py", "a\nb"))[2] == [("read_file", {"path": "a\nb"})]                       # a real line break in a string
    assert play(QWEN, '<tool_call>{"name": "now"}</tool_call>')[2] == [("now", {})]
    assert play(QWEN, "Just  text \n\n with gaps.\n") == ("Just  text \n\n with gaps.", "", [], None, "stop")
    # broken: the text comes back whole, with the reason
    for text, why in [(good.replace("}}", "}"), "not valid JSON"), (good.replace("name", "nom"), "no function name"),
                      (good.replace('{"path": "a.py"}', '"x"'), "not valid JSON"), (good.replace('{"path": "a.py"}', "[1]"), "not a JSON object"),
                      (good.replace("arguments", "parameters"), "no arguments, but 'parameters'")]:
        content, _, calls, problem, _ = play(QWEN, text)
        assert content == text and not calls and why in problem, (content, problem)
    content, _, calls, problem, end = play(QWEN, good[:50], reason_cut=True)
    assert content == good[:50] and not calls and "max_tokens" in problem and end == "length", (content, problem, end)
    content, _, calls, problem, _ = play(QWEN, '```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```')
    assert content and not calls and "did not mark" in problem
    assert play(QWEN, '{"name": "Ann", "arguments": {}}')[3] is None                  # JSON that is no call
    assert play(QWEN, "a " + good, tools=()) == ("a " + good, "", [], None, "stop")      # nobody asked for calls: text as it is


def test_thinking():
    if not QWEN3:
        return
    good = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>'
    call = ("read_file", {"path": "a.py"})
    assert play(QWEN3, "<think>\nHm.\n</think>\n\nHello.", tools=()) == ("Hello.", "Hm.\n", [], None, "stop")
    assert play(QWEN3, "<think>\nHm.\n</think>\n\n" + good) == ("", "Hm.\n", [call], None, "stop")
    assert play(QWEN3, "<think>\nHm. " + good)[2] == [call]                              # it never stopped thinking
    assert play(QWEN3, "<think>\nI could use <tool_call> here.\n</think>\n\nNo need.")[0] == "No need."


def test_function():
    """Qwen3.5's form: values are plain text, and the tool's description says what kind they are."""
    if not QWEN35.exists():
        return
    types = {"edit": {"path": {"type": "string"}, "line": {"type": "integer"}, "all": {"type": "boolean"}, "size": {"type": "number"},
                      "todo": {"type": "array"}, "opt": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "to": {"type": ["string", "null"]}}}

    def call(**p):
        return "<tool_call>\n<function=edit>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in p.items()) + "</function>\n</tool_call>"

    def one(text, **kw):
        return play(QWEN35, text, tools=("edit",), types=types, **kw)
    got = one("I edit.\n\n" + call(path="a.py", line="12", all="true", size="0.5", todo='[{"a": 1}]', opt="null", to="5"))
    assert got == ("I edit.", "", [("edit", dict(path="a.py", line=12, all=True, size=0.5, todo=[{"a": 1}], opt=None, to="5"))], None, "stop"), got
    # code stays as it is: spaces and empty lines at both ends, line breaks, marks of this very form inside
    for code in ("    x = 1\n\n    return x\n", "\n\nif a < b:\n\tpass\n\n", "", "a </parameter> b <parameter=x> c", "see <function=f>\n</function> there",
                 '{"path": "1"}', "007", "true"):
        assert one(call(path=code, line="1"))[2] == [("edit", {"path": code, "line": 1})], repr(code)
    assert one(call(line="twelve", all="maybe"))[2] == [("edit", {"line": "twelve", "all": "maybe"})]          # not lost: the agent refuses it
    assert one(call(line="3.0", other="[1]"))[2] == [("edit", {"line": 3, "other": "[1]"})]
    assert one(call())[2] == [("edit", {})] and len(one(call(line="1") + "\n" + call(line="2"))[2]) == 2
    good = call(path="a.py", line="1")
    assert one(good.replace("\n</function>\n</tool_call>", ""))[2] == [("edit", {"path": "a.py", "line": 1})]
    assert one(good.replace("</function>", "</function>\n</function>"))[2] == [("edit", {"path": "a.py", "line": 1})]
    for text, why in [(good.replace("<function=edit>", ""), "begin"), (good.replace("</parameter>\n</f", "</f"), "understood"),
                      (good.replace("line", "path"), "twice")]:
        content, _, calls, problem, _ = one(text)
        assert content == text and not calls and why in problem, (content, problem)
    # cut by the limit after a complete parameter: never a call with a part missing
    content, _, calls, problem, end = one(good[:good.index("<parameter=line")], reason_cut=True)
    assert not calls and "max_tokens" in problem and end == "length" and "a.py" in content
    assert "did not mark" in one(good.replace("<tool_call>\n", "").replace("\n</tool_call>", ""))[3]
    # the prompt opens the thought itself
    assert one("Hm.\n</think>\n\n" + good, enable_thinking=True)[:2] == ("", "Hm.\n")
    assert play(QWEN35, "Hm.\n</think>\n\nHello.", tools=(), enable_thinking=True) == ("Hello.", "Hm.\n", [], None, "stop")
    assert play(QWEN35, "Hello.", tools=()) == ("Hello.", "", [], None, "stop")


def test_next_prompt_begins_like_the_last():
    """What the model wrote, sent back by the agent, gives the same tokens: else its state and cache would be lost at every step."""
    if not QWEN35.exists():
        return
    tk = Tokenizer(QWEN35)
    types = {"read_file": TOOLS[0]["function"]["parameters"]["properties"]}
    reply = "Look at it.\n</think>\n\nI read it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na b.py\n</parameter>\n<parameter=first>\n1\n</parameter>\n</function>\n</tool_call>"
    first = tk.encode_chat(CALLED[:2], tools=TOOLS, enable_thinking=True)
    text, thinking, calls, _, _ = play(QWEN35, reply, types=types, enable_thinking=True)
    back = {"role": "assistant", "content": text, "reasoning_content": thinking,
            "tool_calls": [{"id": "c1", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]}
    second = tk.encode_chat([*CALLED[:2], back, CALLED[3]], tools=TOOLS, enable_thinking=True)
    wrote = first + tk.encode(reply + "<|im_end|>", add_special_tokens=False)
    assert second[:len(wrote)] == wrote, tk.decode(second)


def test_harmony():
    if not GPT_OSS:
        return
    think = "<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant"
    args = '{"path":"a.py"}'
    call = ("read_file", {"path": "a.py"})
    for head in ("<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>", " to=functions.read_file<|channel|>commentary json<|message|>",
                 "<|channel|>commentary to=functions.read_file<|constrain|>json<|message|>", "<|channel|>analysis to=functions.read_file code<|message|>"):
        assert play(GPT_OSS, think + head + args) == ("", "Hm.", [call], None, "stop"), head
    head = "<|channel|>commentary to=functions.read_file <|constrain|>json<|message|>"
    assert play(GPT_OSS, think + "<|channel|>commentary<|message|>I look.<|end|><|start|>assistant" + head + args) == ("I look.", "Hm.", [call], None, "stop")
    assert play(GPT_OSS, think + "<|channel|>final<|message|>Hello.<|return|>") == ("Hello.", "Hm.", [], None, "stop")
    content, _, calls, problem, _ = play(GPT_OSS, think + head + '{"path":')
    assert '{"path":' in content and "read_file" in content and not calls and "not valid JSON" in problem
    content, _, calls, problem, _ = play(GPT_OSS, think + head.replace("functions.read_file", "browser.search") + args)
    assert args in content and not calls and "browser.search" in problem
    assert "max_tokens" in play(GPT_OSS, think + head + '{"path":', reason_cut=True)[3]


def test_server():
    """A real model and the OpenAI client: ask, call, result, answer; with and without streaming."""
    import threading

    import uvicorn
    from openai import OpenAI

    from ember import Engine
    from ember.server.app import create_app
    for folder in (QWEN, QWEN3, QWEN35):
        if folder is None or not folder.exists():
            continue
        server = uvicorn.Server(uvicorn.Config(create_app(Engine(str(folder), kv_cache_mb=256, max_seq=2048, sleepable=True)), port=8129, log_level="error"))
        thread = threading.Thread(target=server.run)
        thread.start()
        try:
            while not server.started:
                pass
            client = OpenAI(base_url="http://127.0.0.1:8129/v1", api_key="none")
            tools = [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now",
                                                       "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
            messages = [{"role": "user", "content": "What is the weather in Paris? Use the tool."}]
            r = client.chat.completions.create(model="m", messages=messages, tools=tools, temperature=0).choices[0]
            print(folder.name[:20], r)
            assert r.finish_reason == "tool_calls" and r.message.content is None
            assert "paris" in json.loads(r.message.tool_calls[0].function.arguments)["city"].lower()
            streamed, end = [], None
            for c in client.chat.completions.create(model="m", messages=messages, tools=tools, temperature=0, stream=True):
                if c.choices:
                    streamed += c.choices[0].delta.tool_calls or []
                    end = c.choices[0].finish_reason or end
            assert end == "tool_calls" and streamed[0].index == 0 and streamed[0].function.model_dump() == r.message.tool_calls[0].function.model_dump()
            messages += [r.message.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": r.message.tool_calls[0].id, "content": "17 degrees, rain"}]
            r = client.chat.completions.create(model="m", messages=messages, tools=tools, temperature=0)
            print(r.choices[0].message.content, r.usage.prompt_tokens, r.usage.prompt_tokens_details)
            assert r.choices[0].finish_reason == "stop" and "17" in r.choices[0].message.content
        finally:
            server.should_exit = True
            thread.join()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
