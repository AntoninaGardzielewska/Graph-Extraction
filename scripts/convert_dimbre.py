"""Convert DiMB-RE (Hong et al., JAMIA 2025) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_dimbre.py [OUT_DIR]    # default: data/dimbre

Downloads the corpus (165 titles + abstracts, 30 full Results sections) at a fixed commit
and writes texts/<id>.txt, gold/<id>.json and manifest.json. Conversion rules: data/dimbre/README.md.
"""

import io
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from goldset import Groups, abbreviations, brat, entities, event_relations, graph, snake, write
from graph_extraction.evaluation.scoring import normalize

COMMIT = "03012c98dfcce0e66a7409469f8382799591d6e6"
URL = f"https://codeload.github.com/ScienceNLP-Lab/DiMB-RE/zip/{COMMIT}"
BRAT = "data/brat_v1/processed_files/"
SPLITS = "data/DiMB-RE/ner_reduced_v6.1_trg_abs/{}.json"
ROLES = {"Agent": "Cause", "Theme": "Theme", "Theme2": "Theme"}
RELATIONS = {"AFFECTS", "ASSOCIATED_WITH", "CAUSES", "DECREASES", "HAS_COMPONENT", "IMPROVES", "INCREASES",
             "INTERACTS_WITH", "NEG_ASSOCIATED_WITH", "POS_ASSOCIATED_WITH", "PREDISPOSES", "PREVENTS", "WORSENS"}

README = """# DiMB-RE gold set

Diet-microbiome literature with foods, nutrients, microorganisms, metabolites, diseases,
physiology and more, and the relations between them (INCREASES, IMPROVES, HAS_COMPONENT...),
annotated by domain experts (DiMB-RE, Hong et al., JAMIA 2025,
https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12089768/). 165 PubMed titles + abstracts and 30 full Results
sections (median about 2,000 words): the only set here whose documents span several
pipeline chunks. The repository (https://github.com/ScienceNLP-Lab/DiMB-RE) has no licence
file: research use, ask the authors before redistributing; cite the paper. Rebuild with
`scripts/convert_dimbre.py`.

- `texts/<id>.txt`: the title + abstract (id: PubMed or PMC ID) or the Results section
  (id: `<PMC ID>-RESULT`), unchanged.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split (the authors' train/dev/test, by paper), kind, counts and
  `undirected` relations of each document.

## Conversion

- Entities are the `processed_files` annotations, the set the paper reports on (without
  the Population and Methodology mentions that no relation uses). DiMB-RE has no concept
  IDs: mentions with the same text (case, punctuation ignored) or written
  "long form (SHORT)" are one entity; its name is the longest form, the other forms are
  aliases; its type is the most common type of its mentions.
- Each relation is a trigger with arguments: Agent -> Theme is directed, named by the
  trigger type (`INCREASES`). Theme + Theme2 without an Agent (ASSOCIATED_WITH,
  INTERACTS_WITH and the POS_/NEG_ variants) is undirected, listed under `undirected` in
  the manifest.
- Negated relations are left out; uncertain ones (`Unknown`) are kept.
- Relations are deduplicated; ones whose ends became the same entity are dropped.

Run the pipeline with the same types (`dimbre.yaml` in the repo root):

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def convert(text: str, ann_text: str, dropped: Counter):
    ann = brat(ann_text)
    spans = {i: (s, e, snake(t), surface) for i, (t, s, e, surface) in sorted(ann["T"].items(), key=lambda t: t[1][1])
             if t not in RELATIONS}  # the rest are relation triggers
    groups = Groups()
    for i, (_, _, _, surface) in spans.items():
        groups.union(i, ("form", normalize(surface) or surface))
    for a, b in abbreviations(text, spans):
        groups.union(a, b)
    ents, names = entities({i: (t, s) for i, (_, _, t, s) in spans.items()}, groups)
    events = {e: (typ, [(ROLES[r], a) for r, a in roles if r in ROLES]) for e, (typ, roles) in ann["E"].items()}
    negated = {line.split()[2] for line in ann_text.splitlines() if line.startswith("A") and line.split()[1] == "Negated"}
    return graph(ents, names, event_relations(events, negated), dropped)


def main(out: Path) -> None:
    with urllib.request.urlopen(URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    root = z.namelist()[0].split("/")[0] + "/"
    split = {}
    for s in ("train", "dev", "test"):
        for line in z.read(root + SPLITS.format(s)).decode("utf-8").splitlines():
            if line.strip():
                split[json.loads(line)["doc_key"]] = s
    docs, dropped = [], Counter()
    for name in sorted(n for n in z.namelist() if n.startswith(root + BRAT) and n.endswith(".ann")):
        doc_id, kind = name.split("/")[-1][:-4], name.split("/")[-2]
        text = z.read(name[:-4] + ".txt").decode("utf-8")
        gold, undirected = convert(text, z.read(name).decode("utf-8"), dropped)
        paper = doc_id.removesuffix("-RESULT")
        url = (f"https://pmc.ncbi.nlm.nih.gov/articles/{paper}/" if paper.startswith("PMC")
               else f"https://pubmed.ncbi.nlm.nih.gov/{paper}/")
        docs.append((doc_id, text, gold, {"split": split[paper], "kind": "results" if kind == "results" else "abstract",
                                          "url": url, "undirected": undirected}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/dimbre"))
