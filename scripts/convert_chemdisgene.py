"""Convert the curated ChemDisGene abstracts (Zhang et al., 2022) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_chemdisgene.py [OUT_DIR]    # default: data/chemdisgene

Downloads the 523 abstracts curated by biologists (not the distantly labelled training
set) and writes texts/<id>.txt, gold/<id>.json and manifest.json. Conversion rules:
data/chemdisgene/README.md.
"""

import gzip
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from goldset import concept_graph, pubtator, write

from graph_extraction.evaluation.scoring import normalize

BASE = ("https://media.githubusercontent.com/media/chanzuckerberg/ChemDisGene/"
        "fb304b39d229e83bc29f9e347f52a41d61175def/data/curated/")
RELATIONS = ["approved_relns_ctd_v1.tsv.gz", "approved_relns_new_v1.tsv.gz"]

README = """# ChemDisGene gold set

The curated part of ChemDisGene (Zhang et al., LREC 2022,
https://aclanthology.org/2022.lrec-1.116): PubMed titles and abstracts with chemicals,
diseases and genes, and every relation between them that biologists approved, from CTD
or newly found. Relations are per abstract, not per sentence. CC0; cite the paper.
Rebuild with `scripts/convert_chemdisgene.py`.

This is ChemDisGene's test set (`split` is `test` for all). Its distantly labelled
training set is not included.

- `texts/<id>.txt`: title, newline, abstract. The id is the PubMed ID.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split, PubMed ID and counts of each abstract.

## Conversion

Same rules as `bioredirect` (`concept_graph` in `scripts/goldset.py`):

- An entity is a concept: all mentions with the same MeSH or NCBI Gene ID. Its name is
  its longest form, the other forms are aliases. Concepts sharing a form are one entity.
- Mentions with several IDs ("ERK1/2", 5595|5594) name a concept only if it has no
  mention of its own. Mentions without an ID (-) are grouped by text.
- The predicate is the label without its type prefix, in UPPER_SNAKE_CASE:
  `chem_gene:increases^expression` -> INCREASES_EXPRESSION, `chem_disease:therapeutic`
  and `gene_disease:therapeutic` -> THERAPEUTIC.
- Relations are directed chemical -> gene, chemical -> disease and gene -> disease, so
  the entity types fix the direction. Relations whose ends became the same entity are
  dropped.

Run the pipeline with the same types (`chemdisgene.yaml` in the repo root):

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def fetch(name: str) -> list[str]:
    with urllib.request.urlopen(BASE + name) as r:
        return gzip.decompress(r.read()).decode("utf-8").splitlines()


def split_ids(ids: str, surface: str) -> list[str]:
    return [f"-:{normalize(surface, strip_determiners=False)}"] if ids == "-" else ids.split("|")


def main(out: Path) -> None:
    rels: dict[str, list] = {}
    for name in RELATIONS:
        for line in fetch(name):
            pmid, label, a, b = line.split("\t")
            rels.setdefault(pmid, []).append((label.split(":", 1)[1], a, b))
    docs, dropped = [], Counter()
    for pmid, title, abstract, mentions, _ in pubtator(fetch("abstracts.txt.gz"), split_ids):
        docs.append((pmid, "\n".join(title + abstract), concept_graph(mentions, rels.get(pmid, []), dropped),
                     {"split": "test", "pmid": pmid, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/chemdisgene"))
