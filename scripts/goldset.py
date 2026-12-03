"""Shared helpers for the convert_*.py scripts: merge mentions into entities, write a gold set."""

import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from graph_extraction.core.types import Entity, Extraction, Relation
from graph_extraction.evaluation.scoring import normalize


def snake(s: str) -> str:
    """UPPER_SNAKE_CASE, splitting camelCase: "GeneOrGeneProduct" -> GENE_OR_GENE_PRODUCT."""
    return re.sub(r"[\W_]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)).strip("_").upper()


class Groups:
    """Union-find over mention ids."""

    def __init__(self):
        self.parent: dict = {}

    def find(self, x):
        while self.parent.setdefault(x, x) != x:
            self.parent[x] = x = self.parent[self.parent[x]]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def abbreviations(text: str, spans: dict) -> list[tuple]:
    """Pairs of mention ids written "long form (SHORT)" or "SHORT (long form)", same type and first letter.

    ``spans``: id -> (start, end, type, surface), end exclusive.
    """
    longest_ending = {}
    for i, (s, e, *_ ) in spans.items():
        if e not in longest_ending or s < spans[longest_ending[e]][0]:
            longest_ending[e] = i
    pairs = []
    for b, (s, e, typ, surface) in spans.items():
        before = re.search(r"\S\s*\(\s*$", text[:s])
        a = longest_ending.get(before.start() + 1) if before and re.match(r"\s*\)", text[e:]) else None
        if a is not None and spans[a][2] == typ and spans[a][3][:1].casefold() == surface[:1].casefold():
            pairs.append((a, b))
    return pairs


def entities(mentions: dict, groups: Groups, pick_name=None) -> tuple[list[Entity], dict]:
    """One entity per group of mentions; returns the entities and mention id -> entity name.

    ``mentions``: id -> (type, surface), in text order. The name is ``pick_name(forms)``
    if it returns one, else the longest form; the type is the most common type of the
    group's mentions.
    """
    by_group: dict = {}
    for i in mentions:
        by_group.setdefault(groups.find(i), []).append(i)
    out, names, used = [], {}, set()
    for ids in by_group.values():
        forms = list(dict.fromkeys(mentions[i][1] for i in ids))
        order = [f for f in [pick_name(forms) if pick_name else None] if f]
        order += sorted(forms, key=len, reverse=True)
        name = next((f for f in order if normalize(f) not in used), None)
        if name is None:  # every form already names another entity
            continue
        used.add(normalize(name))
        typ = Counter(mentions[i][0] for i in ids).most_common(1)[0][0]
        out.append(Entity(name=name, type=typ, aliases=[f for f in forms if f != name]))
        names.update({i: name for i in ids})
    return out, names


def relations(triples, dropped: Counter) -> list[Relation]:
    """Deduplicated relations from (subject, predicate, object) names.

    Drops, and counts in ``dropped``, relations with an unknown end (None) and
    self-relations (both ends became the same entity).
    """
    seen = {}
    for s, p, o in triples:
        if s is None or o is None:
            dropped["unresolved end"] += 1
        elif s == o:
            dropped[f"self-relation {p}"] += 1
        else:
            seen.setdefault((s, p, o), None)
    return [Relation(subject=s, predicate=p, object=o) for s, p, o in seen]


def write(out: Path, docs: list[tuple[str, str, Extraction, dict]], readme: str) -> None:
    """Write texts/<id>.txt, gold/<id>.json, manifest.json and README.md.

    ``docs``: (id, text, gold, extra manifest fields). ``readme`` may use {entity_types},
    {relation_types} and {out}.
    """
    (out / "texts").mkdir(parents=True, exist_ok=True)
    (out / "gold").mkdir(exist_ok=True)
    manifest, etypes, rtypes = [], set(), set()
    for doc_id, text, ex, extra in docs:
        (out / "texts" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        (out / "gold" / f"{doc_id}.json").write_text(ex.model_dump_json(indent=2), encoding="utf-8")
        etypes |= {e.type for e in ex.entities}
        rtypes |= {r.predicate for r in ex.relations}
        manifest.append({"id": doc_id, **extra, "words": len(text.split()),
                         "entities": len(ex.entities), "relations": len(ex.relations)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "README.md").write_text(
        readme.format(entity_types=", ".join(sorted(etypes)), relation_types=", ".join(sorted(rtypes)), out=out.as_posix()),
        encoding="utf-8",
    )
    print(f"{len(manifest)} documents, {sum(m['entities'] for m in manifest)} entities, "
          f"{sum(m['relations'] for m in manifest)} relations -> {out}")
    print(f"entity types: {', '.join(sorted(etypes))}\nrelation types: {', '.join(sorted(rtypes))}")


def pubtator(lines: list[str], split_ids=lambda ids, surface: re.split(r"[,;]", ids)):
    """Yield (pmid, title, abstract, mentions, relations) from PubTator lines.

    Mentions are (offset, surface, type, ids); ``split_ids(field, surface)`` turns the ID
    field into a list (default: composites "D1,D2" or "D1;D2"). Relations are
    (predicate, id1, id2) from 5-column lines.
    """
    doc = None
    for line in lines + [""]:
        if not line.strip():
            if doc:
                yield doc
            doc = None
            continue
        if "|t|" in line[:20] or "|a|" in line[:20]:
            pmid, kind, body = line.split("|", 2)
            doc = doc or (pmid, [], [], [], [])
            (doc[1] if kind == "t" else doc[2]).append(body)
            continue
        f = line.split("\t")
        if len(f) == 6:
            doc[3].append((int(f[1]), f[3], f[4], split_ids(f[5], f[3])))
        elif len(f) == 5:
            doc[4].append((f[1], f[2], f[3]))


def concept_graph(mentions, rels, dropped: Counter) -> Extraction:
    """Gold graph from PubTator mentions and (predicate, id1, id2) relations: one entity per concept ID.

    Concepts sharing a form are one entity. Composite mentions (several IDs) name a
    concept only if it has no mention of its own.
    """
    forms: dict[str, dict] = {}  # concept id -> {"single": [(type, text)], "composite": [...]}
    for _, surface, typ, ids in sorted(mentions):
        for i in ids:
            kind = "single" if len(ids) == 1 else "composite"
            forms.setdefault(i, {"single": [], "composite": []})[kind].append((snake(typ), surface))
    ms, groups = {}, Groups()
    for i, f in forms.items():
        for n, m in enumerate(f["single"] or f["composite"]):
            ms[(i, n)] = m
            groups.union((i, n), (i, 0))
            groups.union((i, n), ("form", normalize(m[1]) or m[1]))  # same text, one entity
    ents, names = entities(ms, groups)
    concept = {i: names.get((i, 0)) for i in forms}
    rel_list = relations(((concept.get(a), snake(p), concept.get(b)) for p, a, b in rels), dropped)
    return Extraction(entities=ents, relations=rel_list)


def brat(*anns: str) -> dict:
    """Parse brat standoff (.ann, or .a1 + .a2).

    Returns {"T": id -> (type, start, end, surface), "R": [(type, arg1, arg2)],
    "E": id -> (type, [(role, arg)]), "M": [(type, target)], "equiv": [[ids]]};
    role numbers are dropped (Theme2 -> Theme).
    """
    out = {"T": {}, "R": [], "E": {}, "M": [], "equiv": []}
    for line in "\n".join(anns).splitlines():
        f = line.split("\t")
        if line.startswith("T"):
            typ, *spans = f[1].split(" ")
            nums = [int(x) for x in re.findall(r"\d+", " ".join(spans))]
            out["T"][f[0]] = (typ, nums[0], nums[-1], f[2])
        elif line.startswith("R"):
            typ, *args = f[1].split()
            arg = dict(a.split(":", 1) for a in args)
            out["R"].append((typ, arg["Arg1"], arg["Arg2"]))
        elif line.startswith("E"):
            typ, *args = f[1].split()
            roles = [(re.sub(r"\d+$", "", r), a) for r, a in (x.split(":", 1) for x in args)]
            out["E"][f[0]] = (typ.split(":")[0], roles)
        elif line.startswith("M"):
            out["M"].append(tuple(f[1].split()[:2]))
        elif line.startswith("*"):
            out["equiv"].append(f[1].split()[1:])
    return out


def brat_entities(ann: dict, types=None) -> tuple[list[Entity], dict]:
    """Entities from brat mentions (of ``types``, default all) joined by Equiv or the same form."""
    mentions, groups = {}, Groups()
    for i, (typ, _, _, surface) in sorted(ann["T"].items(), key=lambda t: t[1][1]):
        if types is None or typ in types:
            mentions[i] = (snake(typ), surface)
            groups.union(i, ("form", normalize(surface) or surface))
    for ids in ann["equiv"]:
        for i in ids[1:]:
            if i in mentions and ids[0] in mentions:
                groups.union(i, ids[0])
    return entities(mentions, groups)


ARG_ROLES = {"ToLoc": "TO", "FromLoc": "FROM", "AtLoc": "AT", "Product": "PRODUCT"}


def event_relations(events: dict, skip=frozenset()) -> list[tuple[str, str, str, bool]]:
    """Binary (subject, predicate, object, directed) mention relations from brat events.

    Cause or Instrument -> each Theme, named by the event type (POSITIVE_REGULATION);
    Theme -> ToLoc/FromLoc/AtLoc/Product, named type + _TO/_FROM/_AT/_PRODUCT. Without a
    Cause or Instrument, Themes and Participants are linked pairwise, undirected (Binding).
    An event used as an argument stands for its own Themes; one-participant events and
    events in ``skip`` (e.g. negated) give nothing.
    """
    def ends(arg, seen=()):
        if arg not in events:
            return [arg]
        if arg in seen:
            return []
        return [x for r, a in events[arg][1] if r == "Theme" for x in ends(a, seen + (arg,))]

    out = []
    for eid, (typ, roles) in events.items():
        if eid in skip:
            continue
        by: dict[str, list] = {}
        for r, a in roles:
            by.setdefault(r, []).extend(ends(a))
        p, themes = snake(typ), list(dict.fromkeys(by.get("Theme", [])))
        agents = by.get("Cause", []) + by.get("Instrument", [])
        out += [(s, p, o, True) for s in agents for o in themes]
        out += [(s, f"{p}_{suffix}", o, True) for role, suffix in ARG_ROLES.items() for s in themes for o in by.get(role, [])]
        if not agents:
            group = list(dict.fromkeys(themes + by.get("Participant", [])))
            out += [(a, p, b, False) for i, a in enumerate(group) for b in group[i + 1:]]
    return out


def bionlp_st(url: str, splits: dict, dropped: Counter) -> list[tuple]:
    """Docs (id, text, gold, manifest fields) of a BioNLP-ST event corpus zip (.txt/.a1/.a2).

    ``splits``: folder name -> split; folders without .a2 files (test) are skipped. Negated events are left out.
    """
    with urllib.request.urlopen(url) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    docs = []
    for name in sorted(z.namelist()):
        folder, stem = name.split("/")[-2], name[:-3]
        if not name.endswith(".a2") or folder not in splits:
            continue
        read = lambda ext: z.read(stem + ext).decode("utf-8")
        a1, a2 = brat(read(".a1")), brat(read(".a2"))
        ents, names = brat_entities(a1)
        negated = {t for typ, t in a2["M"] if typ == "Negation"}
        gold, undirected = graph(ents, names, event_relations(a2["E"], negated), dropped)
        pmid = stem.split("/")[-1].removeprefix("PMID-")
        docs.append((pmid, read(".txt"), gold, {"split": splits[folder], "pmid": pmid,
                     "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "undirected": undirected}))
    return docs


def graph(ents: list[Entity], names: dict, triples, dropped: Counter) -> tuple[Extraction, list[list[str]]]:
    """Gold graph from mention-level (subject, predicate, object, directed) triples.

    Also returns the undirected relations as [subject, predicate, object] for the manifest:
    each undirected pair is kept once, and a directed relation wins over an undirected one.
    """
    named = [(names.get(s), p, names.get(o), d) for s, p, o, d in triples]
    directed = {t[:3] for t in named if t[3]}
    undirected: dict = {}
    for s, p, o, d in named:
        if not d and not {(s, p, o), (o, p, s)} & (directed | undirected.keys()):
            undirected[s, p, o] = None
    rels = relations([t[:3] for t in named if t[3]] + list(undirected), dropped)
    kept = {(r.subject, r.predicate, r.object) for r in rels}
    return Extraction(entities=ents, relations=rels), [list(t) for t in undirected if t in kept]
