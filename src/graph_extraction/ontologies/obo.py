import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

from ..core.registry import register
from .base import Concept, Ontology

log = logging.getLogger(__name__)


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@register("ontology", "obo")
class OBOOntology(Ontology):
    """Any OBO Foundry ontology (.obo, .owl, .json) from a file or URL, via
    ``pronto``.

    Args:
        path: local file or URL, e.g.
            ``http://purl.obolibrary.org/obo/mondo.obo``.
        type: entity type for every concept (e.g. DISEASE).
        prefix: keep only IDs with this prefix (``MONDO`` keeps ``MONDO:...``),
            to skip terms imported from other ontologies.
        root: keep only this term and its subclasses (e.g. ``HP:0000118``,
            phenotypic abnormality).
        synonym_scopes: which synonym scopes count as names. RELATED, BROAD
            and NARROW are left out by default because they are not
            equivalent names.
    """

    requires = ("pronto",)
    extra = "ontologies"

    def __init__(
        self,
        path: str,
        type: str,
        prefix: str | None = None,
        root: str | None = None,
        synonym_scopes: Sequence[str] = ("EXACT",),
    ):
        super().__init__(type)
        self.path = path
        self.prefix = prefix.rstrip(":") + ":" if prefix else None
        self.root = root
        self.synonym_scopes = {s.upper() for s in synonym_scopes}
        self._is_url = "://" in path
        if not self._is_url and not Path(path).is_file():
            raise ValueError(f"Ontology file not found: {path}")

    def fingerprint(self) -> str:
        source = self.path if self._is_url else _file_digest(Path(self.path))
        settings = [self.type, self.prefix, self.root, sorted(self.synonym_scopes)]
        return f"obo:{source}:{json.dumps(settings)}"

    def concepts(self) -> Iterable[Concept]:
        try:
            import pronto
        except ImportError as e:
            raise ImportError(
                "OBOOntology requires the 'ontologies' extra: pip install graph-extraction[ontologies]"
            ) from e
        log.info("Parsing ontology %s", self.path)
        ont = pronto.Ontology(self.path)
        terms = ont[self.root].subclasses() if self.root else ont.terms()
        for t in terms:
            if t.obsolete or not t.name:
                continue
            if self.prefix and not t.id.startswith(self.prefix):
                continue
            synonyms = sorted(
                s.description for s in t.synonyms if s.scope in self.synonym_scopes and s.description
            )
            yield Concept(
                id=t.id,
                label=t.name,
                type=self.type,
                synonyms=synonyms,
                definition=str(t.definition) if t.definition else None,
            )
