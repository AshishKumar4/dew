"""Official SDK requests/responses with mocked network I/O, not a Dew server."""

import json
from importlib import import_module

import pytest

from dew.inference import OllamaCompletion, OpenAICompletion
from dew.sampling import Sampling

ollama = pytest.importorskip("ollama", reason="optional inference-clients extra")
openai = pytest.importorskip("openai", reason="optional inference-clients extra")
httpx = import_module("httpx")
httpx2 = import_module("httpx2")


def response(choices, **fields):
    return {"id": "fixture", "model": "tiny", "created": 1, "object": "text_completion",
            "choices": choices, **fields}


def choice(index, text, reason=None, **fields):
    return {"index": index, "text": text, "finish_reason": reason, **fields}


@pytest.fixture
def clients():
    owned = []

    def make(kind, handler):
        calls = []
        module = httpx if kind == "ollama" else httpx2

        def network(request):
            body = json.loads(request.content)
            calls.append(body)
            return handler(module, request, body)

        transport = module.MockTransport(network)
        if kind == "ollama":
            client = ollama.Client(host="http://fixture", transport=transport)
            adapter = OllamaCompletion("tiny", client)
        else:
            client = openai.OpenAI(base_url="http://fixture/v1", api_key="fixture", max_retries=0,
                                   http_client=module.Client(transport=transport))
            adapter = OpenAICompletion("tiny", client)
        owned.append(client)
        return adapter, calls

    yield make
    for client in owned:
        client.close()


def test_a_policys_penalties_reach_the_wire_where_they_mean_the_same_and_refuse_elsewhere(clients):
    """Presence and frequency penalties are OpenAI's, which Dew's follow, and
    vLLM's repetition penalty is Transformers'; controls a remote engine
    applies differently (Ollama's windowed penalties, stripped stop strings)
    are refused rather than dropped."""
    from dataclasses import replace

    task, calls = clients(
        "openai", lambda http, request, body: http.Response(200, json=response([choice(0, "ok")]))
    )
    penalized = Sampling(temperature=0.7, presence_penalty=0.5, frequency_penalty=0.25)
    task("prompt", 5, sampling=penalized)
    assert (calls[0]["presence_penalty"], calls[0]["frequency_penalty"]) == (0.5, 0.25)
    with pytest.raises(ValueError):
        task("prompt", 5, sampling=Sampling(repetition_penalty=1.1))
    replace(task, provider="vllm")("prompt", 5, sampling=Sampling(repetition_penalty=1.1))
    assert calls[1]["repetition_penalty"] == 1.1
    for unmatched in ({"stop": ("\n",)}, {"no_repeat_ngram_size": 3}, {"typical_p": 0.9}):
        with pytest.raises(ValueError):
            replace(task, provider="vllm")("prompt", 5, sampling=Sampling(**unmatched))
    ollama, sent = clients("ollama", lambda http, request, body: http.Response(200, json={"response": "ok"}))
    with pytest.raises(ValueError):
        ollama("prompt", 5, sampling=penalized)
    assert len(calls) == 2 and not sent


@pytest.mark.parametrize("kind", ["ollama", "openai"])
def test_native_streams_and_chat_keep_tools_structured_outputs_and_media(clients, kind):
    def network(http, request, body):
        if request.url.path.endswith("chat") or request.url.path.endswith("chat/completions"):
            message = {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call0", "type": "function", "function": {"name": "verify", "arguments": "{}"}}]}
            if kind == "ollama":
                message["tool_calls"][0]["function"]["arguments"] = {}
                return http.Response(200, json={"message": message, "done": True, "done_reason": "stop"})
            return http.Response(200, json={"id": "chat0", "model": "tiny", "object": "chat.completion",
                                            "created": 1, "choices": [{"index": 0, "message": message,
                                                                       "finish_reason": "tool_calls"}]})
        if kind == "ollama":
            return http.Response(
                200, content='{"response":"part","done":false}\n{"response":"","done":true,"eval_count":1}\n'
            )
        records = [response([choice(0, "part")]), response([choice(0, "", "stop")])]
        return http.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content="".join(f"data: {json.dumps(item)}\n\n" for item in records) + "data: [DONE]\n\n",
        )

    task, calls = clients(kind, network)
    streamed = list(task.stream("prompt", 5, key=7))
    if kind == "ollama":
        assert [chunk.response for chunk in streamed] == ["part", ""]
        options = {"format": {"type": "object"}}
        messages = [{"role": "tool", "content": "verified", "tool_name": "verify", "images": ["aW1hZ2U="]}]
    else:
        assert [chunk.choices[0].text for chunk in streamed] == ["part", ""]
        options = {
            "response_format": {"type": "json_object"},
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        messages = [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}}],
            }
        ]
    tool = {"type": "function", "function": {"name": "verify", "parameters": {"type": "object"}}}
    chat = task.chat(messages, 9, tools=[tool], **options)
    message = chat.message if kind == "ollama" else chat.choices[0].message
    assert message.tool_calls[0].function.name == "verify"
    assert calls[-1]["tools"][0]["function"]["name"] == "verify"
    assert calls[-1]["messages"][0]["content"] == messages[0]["content"]
