import json
import re
from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class LLMClient(ABC):
    @abstractmethod
    def complete(
        self, prompt: str, system: str = "", max_tokens: int = 16000
    ) -> str: ...

    def complete_structured(
        self, prompt: str, schema: type[T], system: str = "", max_tokens: int = 16000
    ) -> T:
        """Return a validated ``schema`` instance.

        Default: put the JSON schema in the system prompt and validate the
        reply. Clients with native structured output should override this.
        """
        instructions = (
            "Respond with only a JSON object matching this JSON schema, "
            "no prose or code fences:\n" + json.dumps(schema.model_json_schema())
        )
        text = self.complete(
            prompt, system=f"{system}\n\n{instructions}".strip(), max_tokens=max_tokens
        )
        return schema.model_validate_json(_FENCE.sub("", text.strip()))
