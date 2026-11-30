"""EDA helpers for the gold sets in ../data. Each function returns a pandas DataFrame.

    from eda import *
    docs = load("bioredirect")
    doc_table(docs).describe()

Gold files have no mention offsets, so mentions are found again in the text: every
whole-word, case-insensitive occurrence of an entity's name or aliases. Sentence
distances (question 12) and the co-occurrence baseline (question 23) rest on that, so
entities whose forms never occur in the text have no position.
"""

import json
import re
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd

from graph_extraction.core.types import Extraction
from graph_extraction.evaluation.scoring import normalize, token_overlap
from graph_extraction.stages.chunker.simple import ParagraphChunker

DATA = Path(__file__).resolve().parents[1] / "data"


def contains_words(a: str, b: str) -> bool:
    """One normalised name occurs in the other as a run of whole words."""
    short, long = sorted((a.split(), b.split()), key=len)
    return bool(short) and any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))

# What the documentation of each set says (questions 2, 11, 17). Undirected predicates
# are only the documented ones; question 11 also measures reverse pairs in the data.
INFO = {
    "bioredirect": dict(text="PubMed titles + abstracts, mixed biomedical topics (BioRED + BioCreative VIII test)",
                        annotation="BioRED plus subject/object by NLM curators (Lai et al. 2025); "
                                   "converted by scripts/convert_bioredirect.py",
                        undirected=set()),  # per relation: manifest "undirected"
    "cdr": dict(text="PubMed titles + abstracts on drugs and adverse effects",
                annotation="MeSH indexers and curators (BioCreative V CDR); converted by scripts/convert_cdr.py",
                undirected=set()),
    "chemdisgene": dict(text="PubMed titles + abstracts on chemicals, diseases and genes",
                        annotation="CTD and new relations approved by biologists (curated ChemDisGene, Zhang et al. 2022); "
                                   "converted by scripts/convert_chemdisgene.py",
                        undirected=set()),
    "gutbrainie": dict(text="PubMed titles + abstracts on the gut-brain axis",
                       annotation="experts, platinum and gold tiers + dev (GutBrainIE, CLEF 2025); "
                                  "converted by scripts/convert_gutbrainie.py",
                       undirected=set()),
    "processbank": dict(text="Campbell Biology textbook paragraphs describing processes",
                        annotation="expert-annotated process structures (Berant et al. 2014); converted by scripts/convert_processbank.py",
                        undirected=set()),
}

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])|\n+")
TOKEN = re.compile(r"[^\s]+")
CHUNKER = ParagraphChunker(4000)  # the pipeline's paragraph chunker at its default size


@dataclass
class Doc:
    id: str
    text: str
    gold: Extraction
    meta: dict

    @cached_property
    def sentences(self) -> list[tuple[int, int]]:
        """(start, end) of each sentence."""
        out, start = [], 0
        for m in SENTENCE_END.finditer(self.text):
            if self.text[start:m.start()].strip():
                out.append((start, m.start()))
            start = m.end()
        if self.text[start:].strip():
            out.append((start, len(self.text)))
        return out

    def sentence_of(self, offset: int) -> int:
        return next(i for i, (s, e) in enumerate(self.sentences) if offset < e or i == len(self.sentences) - 1)

    @cached_property
    def positions(self) -> dict[str, list[tuple[int, int]]]:
        """Entity name -> (start, end) of each occurrence of its name or aliases."""
        out = {}
        for e in self.gold.entities:
            spans = set()
            for form in {e.name, *e.aliases}:
                pattern = r"(?<!\w)" + re.escape(form) + r"(?!\w)"
                spans |= {m.span() for m in re.finditer(pattern, self.text, re.IGNORECASE)}
            out[e.name] = sorted(spans)
        return out

    @cached_property
    def sentence_ids(self) -> dict[str, set[int]]:
        return {n: {self.sentence_of(s) for s, _ in spans} for n, spans in self.positions.items()}

    @cached_property
    def chunk_ids(self) -> dict[str, set[int]]:
        """Entity name -> indices of the pipeline chunks it occurs in."""
        bounds, pos = [], 0
        for chunk in CHUNKER(self.text):
            start = self.text.find(chunk[:50], pos)
            start = pos if start < 0 else start
            bounds.append(start)
            pos = start + 1
        chunk = lambda o: max(i for i, b in enumerate(bounds) if b <= o) if bounds else 0
        return {n: {chunk(s) for s, _ in spans} for n, spans in self.positions.items()}

    @cached_property
    def graph(self) -> nx.Graph:
        """Undirected gold graph, isolated entities included."""
        g = nx.Graph()
        g.add_nodes_from(e.name for e in self.gold.entities)
        g.add_edges_from((r.subject, r.object) for r in self.gold.relations)
        return g


def load(name: str) -> list[Doc]:
    root = DATA / name
    manifest = root / "manifest.json"
    meta = ({d["id"]: d for d in json.loads(manifest.read_text(encoding="utf-8"))} if manifest.exists()
            else {p.stem: {"id": p.stem} for p in sorted((root / "gold").glob("*.json"))})
    return [Doc(i, (root / "texts" / f"{i}.txt").read_text(encoding="utf-8"),
                Extraction.model_validate_json((root / "gold" / f"{i}.json").read_text(encoding="utf-8")), m)
            for i, m in meta.items()]


def datasets() -> list[str]:
    return sorted(d.name for d in DATA.iterdir() if (d / "gold").is_dir())


def dist(s: pd.Series) -> pd.Series:
    """Distribution summary: n, mean, min, p10, median, p90, max."""
    s = pd.Series(s).dropna()
    return pd.Series({"n": len(s), "mean": s.mean(), "min": s.min(), "p10": s.quantile(.1),
                      "median": s.median(), "p90": s.quantile(.9), "max": s.max()}).round(2)


def _technical(token: str) -> bool:
    """Proxy for jargon: digits, inner capitals (mRNA, NF-kB), joined parts (Na+/K+) or very long words."""
    t = token.strip(".,;:()[]{}\"'")
    return bool(re.search(r"\d", t) or re.search(r"\w[A-Z]", t) or re.search(r"\w[-/+]\w", t) or len(t) >= 13)


def _shape(g: nx.Graph) -> str:
    n, m = g.number_of_nodes(), g.number_of_edges()
    if n <= 2:
        return "pair" if m else "single"
    degrees = [d for _, d in g.degree()]
    if m == n - 1:
        return "star" if max(degrees) == n - 1 else "chain" if max(degrees) <= 2 else "tree"
    return "mesh"


def doc_table(docs: list[Doc]) -> pd.DataFrame:
    """One row per document: size, density of annotation, connectivity (questions 1-3, 8, 13-16, 22)."""
    rows = []
    for d in docs:
        g, words = d.graph, len(d.text.split())
        n, m = g.number_of_nodes(), len(d.gold.relations)
        connected = [c for c in nx.connected_components(g) if len(c) > 1]
        largest = g.subgraph(max(nx.connected_components(g), key=len)) if n else nx.Graph()
        tokens = TOKEN.findall(d.text)
        covered = set()
        for spans in d.positions.values():
            for s, e in spans:
                covered.update(range(s, e))
        rows.append({
            "id": d.id, "words": words, "sentences": len(d.sentences), "chars": len(d.text),
            "est_tokens": round(len(d.text) / 4), "chunks": len(CHUNKER(d.text)),
            "entities": n, "relations": m,
            "entities_per_100w": 100 * n / words, "relations_per_100w": 100 * m / words,
            "relations_per_entity": m / n if n else 0,
            "technical_token_share": sum(map(_technical, tokens)) / len(tokens),
            "entity_char_coverage": len(covered) / len(d.text),
            "isolated_share": sum(1 for _, k in g.degree() if k == 0) / n if n else 0,
            "components": len(connected),
            "largest_component_share": largest.number_of_nodes() / n if n else 0,
            "density": nx.density(g) if n > 1 else 0,
            "max_degree": max((k for _, k in g.degree()), default=0),
            "largest_diameter": nx.diameter(largest) if largest.number_of_nodes() > 1 else 0,
            "largest_avg_path": nx.average_shortest_path_length(largest) if largest.number_of_nodes() > 1 else 0,
            "largest_shape": _shape(largest),
        })
    return pd.DataFrame(rows).set_index("id")


def entity_table(docs: list[Doc]) -> pd.DataFrame:
    """One row per entity (questions 4-7, 15)."""
    rows = []
    for d in docs:
        low = d.text.lower()
        for e in d.gold.entities:
            rows.append({
                "doc": d.id, "name": e.name, "type": e.type, "aliases": len(e.aliases),
                "name_tokens": len(e.name.split()),
                "name_verbatim": e.name in d.text,  # exact, case-sensitive substring
                "name_case_insensitive": e.name.lower() in low,
                "any_form_found": bool(d.positions[e.name]),  # whole word, name or alias
                "occurrences": len(d.positions[e.name]),
                "degree": d.graph.degree(e.name),
            })
    return pd.DataFrame(rows)


def relation_table(docs: list[Doc], name: str) -> pd.DataFrame:
    """One row per relation (questions 9-12, 22)."""
    undirected = INFO.get(name, {}).get("undirected", set())
    rows = []
    for d in docs:
        types = {e.name: e.type for e in d.gold.entities}
        triples = {(r.subject, r.predicate, r.object) for r in d.gold.relations}
        for r in d.gold.relations:
            a, b = d.sentence_ids[r.subject], d.sentence_ids[r.object]
            ca, cb = d.chunk_ids[r.subject], d.chunk_ids[r.object]
            rows.append({
                "doc": d.id, "subject": r.subject, "predicate": r.predicate, "object": r.object,
                "subject_type": types[r.subject], "object_type": types[r.object],
                "sentence_distance": min((abs(x - y) for x in a for y in b), default=None),
                "same_chunk": bool(ca & cb) if ca and cb else None,
                "reverse_exists": (r.object, r.predicate, r.subject) in triples,
                "documented_undirected": undirected == "all" or r.predicate in undirected
                                         or [r.subject, r.predicate, r.object] in d.meta.get("undirected", []),
            })
    df = pd.DataFrame(rows)
    df["sentence_distance"] = df["sentence_distance"].astype("Int64")
    return df


def direction_from_text(rel: pd.DataFrame) -> float:
    """Share of directed relations whose entity types don't fix the direction (question 11).

    True when both ends have the same type, or the same predicate also links the types
    the other way round somewhere in the set: only then must a model read the direction
    from the text rather than from the types.
    """
    d = rel[~rel.documented_undirected]
    triples = list(zip(d.subject_type, d.predicate, d.object_type))
    patterns = set(triples)
    return float(pd.Series([a == b or (b, p, a) in patterns for a, p, b in triples]).mean())


def distance_buckets(rel: pd.DataFrame) -> pd.Series:
    """Share of relations in the same sentence, adjacent sentences, 2+ apart, or not located (question 12).

    Distance is the closest pair of occurrences, so cross-sentence shares are a lower bound.
    """
    d = rel["sentence_distance"]
    share = lambda mask: mask.fillna(False).astype(bool).mean()
    return pd.Series({
        "same sentence": share(d == 0), "adjacent sentences": share(d == 1),
        "2+ sentences apart": share(d >= 2), "end not found in text": d.isna().mean(),
    }).round(3)


def near_duplicates(docs: list[Doc], threshold: float = 0.8) -> pd.DataFrame:
    """Entity pairs in one document whose names nest as whole words or overlap >= threshold (question 19)."""
    rows = []
    for d in docs:
        names = [(e.name, normalize(e.name, strip_determiners=False), e.type) for e in d.gold.entities]
        for (a, na, ta), (b, nb, tb) in combinations(names, 2):
            if na and nb and (contains_words(na, nb) or token_overlap(na, nb) >= threshold):
                rows.append({"doc": d.id, "a": a, "b": b, "same_type": ta == tb,
                             "overlap": round(token_overlap(na, nb), 2)})
    return pd.DataFrame(rows, columns=["doc", "a", "b", "same_type", "overlap"])


def cooccurrence_baseline(docs: list[Doc]) -> pd.DataFrame:
    """Unlabelled, undirected pair scores of linking every two entities that co-occur (question 23).

    Windows: same sentence, within 1 sentence, anywhere in the document. Gold pairs
    ignore predicate and direction; so does the baseline, so this is an upper bound
    on what co-occurrence alone gets.
    """
    windows = {"same sentence": 0, "within 1 sentence": 1, "whole document": None}
    tp = {w: 0 for w in windows}
    pred = dict(tp)
    gold_total = 0
    for d in docs:
        gold = {frozenset((r.subject, r.object)) for r in d.gold.relations}
        gold_total += len(gold)
        for w, k in windows.items():
            pairs = {frozenset((a, b)) for a, b in combinations(d.sentence_ids, 2)
                     if k is None or any(abs(x - y) <= k for x in d.sentence_ids[a] for y in d.sentence_ids[b])}
            if k is not None:  # entities never found in the text can't co-occur
                pairs = {p for p in pairs if all(d.sentence_ids[n] for n in p)}
            pred[w] += len(pairs)
            tp[w] += len(pairs & gold)
    rows = []
    for w in windows:
        p = tp[w] / pred[w] if pred[w] else 0
        r = tp[w] / gold_total if gold_total else 0
        rows.append({"window": w, "predicted_pairs": pred[w], "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if p + r else 0})
    return pd.DataFrame(rows).set_index("window").round(3)


def schema(docs: list[Doc]) -> tuple[set[str], set[str]]:
    """Entity types and predicates used in the documents."""
    return ({e.type for d in docs for e in d.gold.entities},
            {r.predicate for d in docs for r in d.gold.relations})


def show(doc: Doc, max_relations: int = 40) -> None:
    """Print a document's text and gold triples, for spot checks (questions 18, 20)."""
    print(f"== {doc.id}  {doc.meta}\n\n{doc.text}\n")
    print(f"-- {len(doc.gold.entities)} entities: " + "; ".join(f"{e.name} [{e.type}]" for e in doc.gold.entities))
    print(f"\n-- {len(doc.gold.relations)} relations:")
    for r in doc.gold.relations[:max_relations]:
        print(f"   {r.subject}  --{r.predicate}-->  {r.object}")
