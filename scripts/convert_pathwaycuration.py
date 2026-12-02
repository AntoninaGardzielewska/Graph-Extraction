"""Convert the BioNLP-ST 2013 Pathway Curation corpus into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_pathwaycuration.py [OUT_DIR]    # default: data/pathwaycuration

Downloads the train and devel abstracts (test annotations are not public) and writes
texts/<id>.txt, gold/<id>.json and manifest.json. Conversion rules: data/pathwaycuration/README.md.
"""

import sys
from collections import Counter
from pathlib import Path

from goldset import bionlp_st, write

URL = "https://github.com/openbiocorpora/bionlp-st-2013-pc/archive/refs/heads/master.zip"
SPLITS = {"train": "train", "devel": "dev"}

README = """# Pathway Curation gold set

PubMed abstracts on molecular pathways (signalling, metabolism, modification) with genes,
complexes, chemicals and cellular components and the reactions between them, annotated
by experts for the BioNLP Shared Task 2013 (Ohta et al.; overview Pyysalo et al., BMC
Bioinformatics 2015, https://doi.org/10.1186/1471-2105-16-S10-S2). Train and devel only:
the test annotations were never released. Annotations CC BY-SA 3.0 (NaCTeM), abstracts
under PubMed terms; cite the paper. Rebuild with `scripts/convert_pathwaycuration.py`.

- `texts/<id>.txt`: title and abstract, unchanged. The id is the PubMed ID.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split, PubMed ID, counts and `undirected` relations of each abstract.

## Conversion

- An entity is the mentions linked as `Equiv` or with the same text (case, punctuation
  ignored); its name is the longest form, the other forms are aliases.
- Events become binary relations named after the event type:
  - Cause -> each Theme (directed): `PHOSPHORYLATION`, `POSITIVE_REGULATION`...
  - Theme -> ToLoc / FromLoc / AtLoc / Product (directed): type + `_TO`, `_FROM`, `_AT`, `_PRODUCT`
    (`CONVERSION_PRODUCT`: substrate -> product).
  - No Cause: Themes and Participants pairwise (`BINDING`, `PATHWAY`...), undirected,
    listed under `undirected` in the manifest.
- An event that is an argument of another stands for its own Themes: "A induces
  phosphorylation of B" gives A -> POSITIVE_REGULATION -> B.
- Events with one participant ("B is phosphorylated") give no relation; negated events
  are left out, speculative ones kept; Site arguments are dropped.
- Relations are deduplicated; ones whose ends became the same entity are dropped.

Run the pipeline with the same types (`pathwaycuration.yaml` in the repo root):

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
    dropped = Counter()
    write(out, bionlp_st(URL, SPLITS, dropped), README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/pathwaycuration"))
