"""Convert GutBrainIE (CLEF 2025; Martinelli et al., 2026) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_gutbrainie.py [OUT_DIR]    # default: data/gutbrainie

Downloads the expert-annotated abstracts (platinum and gold training tiers, dev) and
writes texts/<id>.txt, gold/<id>.json and manifest.json. Conversion rules:
data/gutbrainie/README.md.
"""

import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from goldset import Groups, entities, relations, snake, write

from graph_extraction.core.types import Extraction
from graph_extraction.evaluation.scoring import normalize

BASE = ("https://raw.githubusercontent.com/MMartinelli-hub/GutBrainIE/"
        "ae36cc5d0d31320cd2f548668027c3ab761e91f1/Annotations/")
FILES = {  # (split, tier) -> file
    ("train", "platinum"): "Train/platinum_quality/json_format/train_platinum.json",
    ("train", "gold"): "Train/gold_quality/json_format/train_gold.json",
    ("dev", "dev"): "Dev/json_format/dev.json",
}

README = """# GutBrainIE gold set

PubMed titles and abstracts on the gut-brain axis with entities, concept links and
relations annotated by experts, from GutBrainIE (CLEF 2025; Martinelli et al., Findings
of EACL 2026, https://arxiv.org/abs/2602.04320). Relations hold between entities anywhere
in the title and abstract. MIT licence; cite the paper. Rebuild with
`scripts/convert_gutbrainie.py`.

Only the expert tiers: training `platinum` (reviewed by external specialists) and `gold`,
and `dev` (`split` and `tier` in the manifest). The silver (students) and bronze
(automatic) tiers are left out; test annotations are not public.

- `texts/<id>.txt`: title, newline, abstract. The id is the PubMed ID.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split, tier, PubMed ID and counts of each abstract.

## Conversion

- An entity is a concept: all mentions with the same URI. Its name is its longest form,
  the other forms are aliases; its type is the most common label of its mentions.
- Concepts that share a form (case, punctuation ignored) are one entity.
- Relations link mentions (by offset); each end becomes its entity. Relations are
  directed subject -> object as annotated, and several predicates link two entities of
  the same type (AFFECT and IS_A: DDF -> DDF). INTERACT and COMPARED_TO read as
  symmetric but are kept as annotated.
- Labels and predicates are turned into UPPER_SNAKE_CASE ("is linked to" -> IS_LINKED_TO).
  DDF is "disease, disorder or finding".
- Relations are deduplicated; ones whose ends became the same entity are dropped.

Run the pipeline with the same types (`gutbrainie.yaml` in the repo root):

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def convert(doc: dict, dropped: Counter) -> Extraction:
    mentions, groups = {}, Groups()
    for e in sorted(doc["entities"], key=lambda e: (e["location"] != "title", e["start_idx"])):
        key = (e["location"], e["start_idx"], e["end_idx"])
        mentions[key] = (snake(e["label"]), e["text_span"])
        groups.union(key, ("uri", e["uri"]))
        groups.union(key, ("form", normalize(e["text_span"], strip_determiners=False) or e["text_span"]))
    ents, names = entities(mentions, groups)

    def end(r, side):
        return names.get((r[f"{side}_location"], r[f"{side}_start_idx"], r[f"{side}_end_idx"]))

    rels = relations(((end(r, "subject"), snake(r["predicate"]), end(r, "object")) for r in doc["relations"]), dropped)
    return Extraction(entities=ents, relations=rels)


def main(out: Path) -> None:
    docs, dropped = [], Counter()
    for (split, tier), path in FILES.items():
        with urllib.request.urlopen(BASE + path) as r:
            data = json.load(r)
        for pmid, doc in data.items():
            meta = doc["metadata"]
            docs.append((pmid, f"{meta['title']}\n{meta['abstract']}", convert(doc, dropped),
                         {"split": split, "tier": tier, "pmid": pmid, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/gutbrainie"))
