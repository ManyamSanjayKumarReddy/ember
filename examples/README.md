# Examples

Start a server first: `ember serve Qwen/Qwen2.5-0.5B-Instruct -d`

| | |
|---|---|
| [`chat.py`](chat.py) | streaming chat with the OpenAI client (`pip install openai`) |
| [`many_users.py`](many_users.py) | twenty questions at once: the server answers them together |
| [`library.py`](library.py) | the engine inside your own program, without a server |
| [`ember.yaml`](ember.yaml) | one model with its settings in a file: `ember serve --config examples/ember.yaml` |
| [`two-models.yaml`](two-models.yaml) | two models in one server |
