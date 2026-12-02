"""Convert RegulaTome (Nastou et al., Database 2024) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_regulatome.py [OUT_DIR]    # default: data/regulatome

Downloads the corpus (train, devel, test) and writes texts/<id>.txt, gold/<id>.json and
manifest.json. Conversion rules: data/regulatome/README.md.
"""

import io
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

from goldset import brat, brat_entities, graph, write
from graph_extraction.evaluation.scoring import label

URL = "https://zenodo.org/api/records/10808330/files/RegulaTome-corpus.tar.gz/content"
SPLITS = {"train": "train", "devel": "dev", "test": "test"}
TYPES = {"Protein", "Chemical", "Complex", "Family"}  # OOS (out of scope) mentions are dropped

README = """# RegulaTome gold set

PubMed abstracts and full-text paragraphs with proteins, families, complexes and
chemicals, and typed, directed regulation and catalysis relations between them, from
RegulaTome (Nastou et al., Database 2024, https://doi.org/10.1093/database/baae095).
Relations were annotated without sentence limits, but over 95% fall within one
sentence. CC BY 4.0; cite the paper. Rebuild with `scripts/convert_regulatome.py`.

- `texts/<id>.txt`: the abstract or paragraph, unchanged. The id is the PubMed ID, with
  `_<n>` for a paragraph of a full-text article.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split, PubMed ID, counts and `undirected` relations of each document.

## Conversion

- RegulaTome has no concept IDs. Mentions linked as `Equiv` (a name and its
  abbreviation) and mentions with the same text (case, punctuation ignored) are one
  entity; its name is the longest form, the other forms are aliases; its type is the
  most common type of its mentions.
- Out-of-scope mentions (type OOS) and `Out-of-scope` relations are dropped, as are
  entity attributes (Mutant, Fusion...).
- Predicates are the relation types in UPPER_SNAKE_CASE, kept at the level annotated:
  CATALYSIS_OF_UBIQUITINATION is a kind of CATALYSIS_OF_SMALL_PROTEIN_CONJUGATION, and
  POSITIVE_REGULATION a kind of REGULATION, but each counts as its own predicate.
- Relations are directed Arg1 -> Arg2 (regulator -> regulated, enzyme -> substrate),
  except COMPLEX_FORMATION, which is symmetric: kept once per pair and listed under
  `undirected` in the manifest.
- Relations are deduplicated; ones whose ends became the same entity are dropped.

Run the pipeline with the same types (`regulatome.yaml` in the repo root):

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def main(out: Path) -> None:
    with urllib.request.urlopen(URL) as r:
        tar = tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz")
    files = {m.name: m for m in tar.getmembers() if m.isfile()}
    read = lambda name: tar.extractfile(files[name]).read().decode("utf-8")
    docs, dropped = [], Counter()
    for name in sorted(files):
        folder, stem = name.split("/")[-2], name[:-4]
        if not name.endswith(".ann") or folder not in SPLITS:
            continue
        ann = brat(read(name))
        ents, names = brat_entities(ann, TYPES)
        triples = [(a, label(t), b, t != "Complex_formation") for t, a, b in ann["R"] if t != "Out-of-scope"]
        gold, undirected = graph(ents, names, triples, dropped)
        doc_id = stem.split("/")[-1]
        pmid = doc_id.split("_")[0]
        docs.append((doc_id, read(stem + ".txt"), gold, {"split": SPLITS[folder], "pmid": pmid,
                     "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "undirected": undirected}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/regulatome"))
