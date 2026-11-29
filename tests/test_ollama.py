import json

from graph_extraction import Entity, Extraction, build_spec
from graph_extraction.llm_clients import ollama


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return self.payload


def test_ollama_complete_sends_chat_request(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return FakeResponse({"message": {"content": "Hello"}})

    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake_urlopen)
    client = build_spec("llm", {"name": "ollama", "model": "qwen2.5:7b-instruct"})

    assert client.complete("Say hello", system="Be concise", max_tokens=50) == "Hello"
    request, timeout = calls[0]
    body = json.loads(request.data)
    assert request.full_url == "http://localhost:11434/api/chat"
    assert body["model"] == "qwen2.5:7b-instruct"
    assert body["messages"] == [
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Say hello"},
    ]
    assert body["options"]["num_predict"] == 50
    assert body["stream"] is False
    assert timeout == 120


def test_ollama_complete_structured_uses_schema_format(monkeypatch):
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data))
        return FakeResponse(
            {
                "message": {
                    "content": '{"entities":[{"name":"A","type":"GENE"}],"relations":[]}'
                }
            }
        )

    monkeypatch.setattr(ollama.urllib.request, "urlopen", fake_urlopen)
    client = ollama.OllamaClient()

    result = client.complete_structured("Extract", Extraction)

    assert result.entities == [Entity(name="A", type="GENE")]
    assert calls[0]["format"] == Extraction.model_json_schema()
