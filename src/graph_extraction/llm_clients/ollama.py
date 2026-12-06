import json
import urllib.request
from typing import Any

from ..core.registry import register
from .base import LLMClient, T


@register("llm", "ollama")
class OllamaClient(LLMClient):
    """A local model served by Ollama's chat API.

    Args:
        model: an Ollama model tag, pulled with ``ollama pull``.
        base_url: where Ollama listens.
        timeout: seconds to wait for one reply.
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        base_url: str = "http://localhost:11434",
        timeout: float = 120,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _chat(
        self, prompt: str, system: str, max_tokens: int, format: Any = None
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        if format is not None:
            body["format"] = format

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())

        message = payload.get("message") if isinstance(payload, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise RuntimeError("Ollama returned no message content")
        return content

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> str:
        return self._chat(prompt, system, max_tokens)

    def complete_structured(
        self, prompt: str, schema: type[T], system: str = "", max_tokens: int = 16000
    ) -> T:
        content = self._chat(
            prompt,
            system,
            max_tokens,
            format=schema.model_json_schema(),
        )
        return schema.model_validate_json(content)
