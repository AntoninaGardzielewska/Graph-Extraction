from typing import Any

from ..core.registry import register
from .base import LLMClient, T


@register("llm", "anthropic")
class AnthropicClient(LLMClient):
    """Claude via the Anthropic SDK.

    Args:
        model: Claude model ID.
        effort: optional ``output_config.effort`` (low|medium|high|xhigh|max).
        client: a pre-built ``anthropic.Anthropic`` (or a fake, for tests).
            If omitted one is created from ``client_kwargs``, which go to the
            ``anthropic.Anthropic`` constructor (``timeout``, ``max_retries``,
            ``base_url``...). Credentials come from the environment.
    """

    requires = ("anthropic",)

    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        effort: str | None = None,
        client: Any = None,
        client_kwargs: dict[str, Any] | None = None,
    ):
        if client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ImportError(
                    "AnthropicClient requires the 'anthropic' extra: "
                    "pip install graph-extraction[anthropic]"
                ) from e
            client = anthropic.Anthropic(**(client_kwargs or {}))
        self.client = client
        self.model, self.effort = model, effort

    def _kwargs(self) -> dict[str, Any]:
        return {"output_config": {"effort": self.effort}} if self.effort else {}

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            **self._kwargs(),
        )
        if msg.stop_reason == "refusal":
            raise RuntimeError("The model declined the request (stop_reason=refusal)")
        return "".join(b.text for b in msg.content if b.type == "text")

    def complete_structured(
        self, prompt: str, schema: type[T], system: str = "", max_tokens: int = 16000
    ) -> T:
        msg = self.client.messages.parse(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            **self._kwargs(),
        )
        if msg.parsed_output is None:
            raise RuntimeError(f"No structured output (stop_reason={msg.stop_reason})")
        return msg.parsed_output
