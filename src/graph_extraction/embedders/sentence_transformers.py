from typing import Any

from ..core.registry import register
from .base import Embedder


@register("embedder", "sentence_transformers")
class SentenceTransformersEmbedder(Embedder):
    """Local embeddings with ``sentence-transformers``.

    Args:
        model: a Hugging Face model name. The default is a small general-purpose
            model; for biomedical names try
            ``cambridgeltl/SapBERT-from-PubMedBERT-fulltext``.
        device: ``"cpu"``, ``"cuda"``, ``"mps"``... (auto-detected if omitted).
        batch_size: texts per forward pass.
    """

    requires = ("sentence_transformers",)
    extra = "embeddings"

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        batch_size: int = 64,
        model_kwargs: dict[str, Any] | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "SentenceTransformersEmbedder requires the 'embeddings' extra: "
                "pip install graph-extraction[embeddings]"
            ) from e
        self.model = SentenceTransformer(model, device=device, **(model_kwargs or {}))
        self.model_name = model
        self.batch_size = batch_size

    @property
    def cache_key(self) -> str:
        return f"sentence_transformers:{self.model_name}"

    def embed(self, texts: list[str]):
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
