"""Convert BioREDirect (Lai et al., 2025) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_bioredirect.py [OUT_DIR]    # default: data/bioredirect

Downloads the 1,000 annotated abstracts (BioRED's 600 plus the 400 of the BioCreative
VIII test) and writes texts/<id>.txt, gold/<id>.json and manifest.json. Conversion
rules: data/bioredirect/README.md.
"""

import io
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from goldset import concept_graph, pubtator, write

URL = "https://ftp.ncbi.nlm.nih.gov/pub/lu/BioREDirect/datasets.zip"
SPLITS = ["train", "dev", "test", "bc8_test"]
TYPES = {"Organism": "OrganismTaxon"}  # 4 stray mentions in bc8_test

README = """# BioREDirect gold set

BioRED with direction: PubMed titles and abstracts with entities and relations annotated
by NLM biocurators, plus the subject of each relation (Lai et al., 2025,
https://doi.org/10.1093/bioinformatics/btaf226). The 600 BioRED abstracts (train, dev,
test) and the 400 of the BioCreative VIII test (bc8_test, the paper's test set).
Relations hold between concepts anywhere in the abstract. Public domain (US Government
work); cite the paper. Rebuild with `scripts/convert_bioredirect.py`.

- `texts/<id>.txt`: title, newline, abstract.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split, PubMed ID, counts and `undirected` relations of each abstract.

## Conversion

- An entity is a concept: all mentions with the same database ID (MeSH, NCBI Gene, ...).
  Its name is its longest form, the other forms are aliases; its type is the most
  common type of its mentions.
- Concepts that share a form (case, punctuation ignored) are one entity, since text
  can't tell them apart: mostly one gene under a human and a rodent ID ("STAT3").
- Composite mentions ("breast and ovarian cancer", two IDs) name a concept only if it
  has no mention of its own; such concepts then share that one entity.
- Relations whose ends became the same entity are dropped; the novelty label is dropped.
- Types and predicates are turned into UPPER_SNAKE_CASE (GeneOrGeneProduct -> GENE_OR_GENE_PRODUCT).
- A relation's subject is the concept BioREDirect marks as `Subject`, its object the other.
- Relations with no subject are undirected (13%, mostly ASSOCIATION): kept in the order
  BioREDirect lists them and listed under `undirected` in the manifest, so they can be
  scored as symmetric.
- The 4 mentions typed `Organism` are ORGANISM_TAXON.

Run the pipeline with the same types (`bioredirect.yaml` in the repo root):

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def subjects(lines: list[str]) -> dict:
    """(pmid, {id1, id2}) -> subject id, from "pmid  id1  id2  Subject:id" lines."""
    out = {}
    for line in lines:
        f = line.split("\t")
        if len(f) == 4 and f[3].startswith("Subject:"):
            out[(f[0], frozenset(f[1:3]))] = f[3].split(":", 1)[1]
    return out


def main(out: Path) -> None:
    with urllib.request.urlopen(URL) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
        files = {s: z.read(f"bioredirect/bioredirect_{s}.pubtator").decode("utf-8").splitlines() for s in SPLITS}
    docs, dropped = [], Counter()
    for split, lines in files.items():
        subj = subjects(lines)
        for pmid, title, abstract, mentions, rels in pubtator(lines):
            mentions = [(o, s, TYPES.get(t, t), ids) for o, s, t, ids in mentions]
            directed, undirected = [], []
            for p, a, b in rels:
                s = subj.get((pmid, frozenset((a, b))))
                (undirected if s is None else directed).append((p, b, a) if s == b else (p, a, b))
            ex = concept_graph(mentions, directed + undirected, dropped)
            und = concept_graph(mentions, undirected, Counter()).relations  # same mentions, same names
            docs.append((pmid, "\n".join(title + abstract), ex,
                         {"split": split, "pmid": pmid, "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                          "undirected": [[r.subject, r.predicate, r.object] for r in und]}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/bioredirect"))
