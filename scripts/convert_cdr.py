"""Convert BC5CDR (BioCreative V CDR, Li et al., 2016) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_cdr.py [OUT_DIR]    # default: data/cdr

Downloads the corpus and keeps the development and test splits (the published numbers
are on test; training is left out). Writes texts/<id>.txt, gold/<id>.json and
manifest.json. Conversion rules: data/cdr/README.md.
"""

import io
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from goldset import concept_graph, write

from graph_extraction.evaluation.scoring import normalize

URL = "https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/CDR_Data.zip"
SPLITS = {"dev": "CDR_DevelopmentSet", "test": "CDR_TestSet"}

README = """# CDR gold set

PubMed titles and abstracts with chemicals, diseases and chemical-induced disease
relations annotated by MeSH indexers and curators, from the BioCreative V CDR task
(Li et al., 2016, https://doi.org/10.1093/database/baw068). Relations hold at document
level: a chemical induces a disease anywhere in the abstract. Free for research; cite
the paper. Development and test splits only; the published numbers are on test
(`split` in the manifest). Rebuild with `scripts/convert_cdr.py`.

Published CDR scores mostly give the model the gold entities; this pipeline also finds
the entities, so its scores are not directly comparable.

- `texts/<id>.txt`: title, newline, abstract. The id is the PubMed ID.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split, PubMed ID and counts of each abstract.

## Conversion

Same rules as `bioredirect` (`concept_graph` in `scripts/goldset.py`):

- An entity is a concept: all mentions with the same MeSH ID. Its name is its longest
  form, the other forms are aliases. Concepts sharing a form are one entity.
- Mentions with two IDs ("RD", C467567|D003907) or a composite text name a concept only
  if it has no mention of its own. Mentions without an ID (-1) are grouped by text.
- One predicate, INDUCES, directed chemical -> disease. Relations whose ends became the
  same entity are dropped.

Only chemicals, diseases and this one relation are annotated, so anything else the
pipeline extracts counts against its precision: restrict it with the config below.

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def documents(data: bytes, split_file: str):
    """Yield (pmid, title, abstract, mentions, relations) from a PubTator file in the zip."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        lines = z.read(f"CDR_Data/CDR.Corpus.v010516/{split_file}.PubTator.txt").decode("utf-8").splitlines()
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
        if len(f) >= 6:
            ids = [f"-1:{normalize(f[3], strip_determiners=False)}" if i == "-1" else i for i in f[5].split("|")]
            doc[3].append((int(f[1]), f[3], f[4], ids))
        elif len(f) == 4 and f[1] == "CID":
            doc[4].append(("INDUCES", f[2], f[3]))


def main(out: Path) -> None:
    with urllib.request.urlopen(URL) as r:
        data = r.read()
    docs, dropped = [], Counter()
    for split, name in SPLITS.items():
        for pmid, title, abstract, mentions, rels in documents(data, name):
            docs.append((pmid, "\n".join(title + abstract), concept_graph(mentions, rels, dropped),
                         {"split": split, "pmid": pmid, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/cdr"))
