"""Embedding index over ontology concepts, cached on disk."""

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from ...embedders.base import Embedder
from ...ontologies.base import Concept, Ontology
from .index import compatible

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "graph_extraction"


class ConceptIndex:
    """Fixed set of ontology concepts, searchable by name and context vectors.

    Every label and synonym gets a name vector; every concept gets a context
    vector from ``"label: definition"``. A mention's score against a concept
    is ``w * max_synonym cos(name) + (1 - w) * cos(context)``.

    Vectors are cached in ``cache_dir`` (``None`` disables caching), keyed by
    the ontology's fingerprint and the embedder, so each ontology is only
    embedded once per model.
    """

    def __init__(
        self,
        ontologies: Sequence[Ontology],
        embedder: Embedder,
        cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
        batch_size: int = 4096,
    ):
        import numpy as np

        self._np = np
        self.concepts: list[Concept] = []
        name_rows, ctx_rows, owners = [], [], []
        for ont in ontologies:
            concepts, names, contexts = self._load(ont, embedder, cache_dir, batch_size)
            offset = len(self.concepts)
            self.concepts.extend(concepts)
            ctx_rows.append(contexts)
            name_rows.append(names)
            owners.extend(offset + i for i, c in enumerate(concepts) for _ in c.names)
        dim = None
        if self.concepts:
            self.names = np.concatenate(name_rows).astype(np.float32)
            self.contexts = np.concatenate(ctx_rows).astype(np.float32)
            dim = self.names.shape[1]
        else:
            self.names = self.contexts = np.zeros((0, 0), dtype=np.float32)
        self.owner = np.array(owners, dtype=np.int64)  # name row -> concept
        self.types = np.array([c.type for c in self.concepts])
        self.by_id = {c.id: c for c in self.concepts}
        self._by_name: dict[str, list[int]] = {}
        for i, c in enumerate(self.concepts):
            for n in c.names:
                bucket = self._by_name.setdefault(n.casefold(), [])
                if i not in bucket:
                    bucket.append(i)
        self._masks: dict[str, object] = {}
        log.info("Ontology index: %d concepts, %d names, dim %s", len(self.concepts), len(self.owner), dim)

    def _load(self, ont: Ontology, embedder: Embedder, cache_dir, batch_size):
        np = self._np
        path = None
        if cache_dir is not None:
            key = hashlib.sha256(f"{ont.fingerprint()}|{embedder.cache_key}".encode()).hexdigest()[:32]
            path = Path(cache_dir) / f"concepts-{key}.npz"
            if path.exists():
                data = np.load(path, allow_pickle=False)
                concepts = [Concept(**c) for c in json.loads(str(data["concepts"]))]
                log.info("Loaded %d cached concepts from %s", len(concepts), path)
                return concepts, data["names"], data["contexts"]

        concepts = list(ont.concepts())
        names = [n for c in concepts for n in c.names]
        contexts = [f"{c.label}: {c.definition}" if c.definition else c.label for c in concepts]
        log.info("Embedding %d names of %d %s concepts (cached after the first run)", len(names), len(concepts), ont.type)

        def embed(texts):
            if not texts:
                return np.zeros((0, 0), dtype=np.float32)
            return np.concatenate(
                [np.asarray(embedder.embed(texts[i : i + batch_size]), dtype=np.float32) for i in range(0, len(texts), batch_size)]
            )

        name_vecs, ctx_vecs = embed(names), embed(contexts)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                names=name_vecs,
                contexts=ctx_vecs,
                concepts=np.array(json.dumps([c.__dict__ for c in concepts])),
            )
            tmp.replace(path)
        return concepts, name_vecs, ctx_vecs

    def _type_mask(self, type_: str):
        if type_ not in self._masks:
            self._masks[type_] = self._np.array([compatible(t, type_) for t in self.types], dtype=bool)
        return self._masks[type_]

    @property
    def entity_types(self) -> list[str]:
        return list(dict.fromkeys(self.types.tolist()))

    def search(
        self, surface: str, name_vec, ctx_vec, type_: str | None, name_weight: float
    ) -> tuple[Concept, float, bool] | None:
        """Best concept for a mention: ``(concept, score, exact)``.

        If ``surface`` equals a label or synonym (ignoring case) of a
        compatible concept, only those concepts are considered and ``exact``
        is true; the score then picks between homonyms.
        """
        if not self.concepts:
            return None
        np = self._np
        name_scores = self.names @ np.asarray(name_vec, dtype=np.float32)
        # Best synonym per concept, then add the context score.
        best_name = np.full(len(self.concepts), -np.inf, dtype=np.float32)
        np.maximum.at(best_name, self.owner, name_scores)
        scores = name_weight * best_name + (1 - name_weight) * (self.contexts @ np.asarray(ctx_vec, dtype=np.float32))
        if type_ is not None and type_ != "OTHER":
            scores = np.where(self._type_mask(type_), scores, -np.inf)
        exact = [i for i in self._by_name.get(surface.casefold(), []) if np.isfinite(scores[i])]
        if exact:
            i = max(exact, key=lambda j: scores[j])
            return self.concepts[i], float(scores[i]), True
        i = int(np.argmax(scores))
        if not np.isfinite(scores[i]):
            return None
        return self.concepts[i], float(scores[i]), False
