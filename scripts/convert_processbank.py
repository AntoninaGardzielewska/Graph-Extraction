"""Convert ProcessBank (Berant et al., 2014) into a gold set for `graph-extraction eval`.

    uv run python scripts/convert_processbank.py [OUT_DIR]    # default: data/processbank

Downloads the 200 annotated paragraphs (train and test) and writes texts/<id>.txt,
gold/<id>.json and manifest.json. Conversion rules: data/processbank/README.md.
"""

import gzip
import io
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

from goldset import Groups, entities, relations, write

from graph_extraction.core.types import Extraction
from graph_extraction.evaluation.scoring import normalize

URL = "https://ai2-public-datasets.s3.amazonaws.com/processbankdata/processbankdata.tar.gz"
SPLITS = {"train": "bioprocess-bank-structures-train.tar.gz", "test": "bioprocess-bank-structures-test.tar.gz"}
TYPES = {"Trigger": "EVENT", "Entity": "ENTITY"}  # TriggerNot (negated events) is dropped
PREDICATES = {
    "Agent": "AGENT", "Theme": "THEME", "Result": "RESULT", "Loc": "LOCATION", "Source": "SOURCE",
    "Dest": "DESTINATION", "Other": "OTHER", "Cause": "CAUSES", "Cause-or": "CAUSES", "Enable": "ENABLES",
    "Enable-or": "ENABLES", "Prevent": "PREVENTS", "Prevent-or": "PREVENTS", "Super": "PART_OF",
}
COREF = {"Coref", "Same"}
PRONOUNS = {"it", "its", "they", "them", "their", "this", "that", "these", "those", "which", "itself",
            "themselves", "one", "ones", "both", "each", "he", "she", "who", "whose"}
DEMONSTRATIVE = ("this ", "these ", "that ", "those ", "such ", "its ", "their ")

README = """# ProcessBank gold set

Paragraphs describing biological processes from the textbook *Biology* (Campbell & Reece,
2005), each annotated with its process structure: events, their participants and how the
events relate. From ProcessBank (Berant et al., 2014, https://aclanthology.org/D14-1159/),
distributed by AI2. No license is stated with the data and the paragraphs are from a
copyrighted textbook: use it for research, don't republish the texts; cite the paper.
Rebuild with `scripts/convert_processbank.py`.

- `texts/<id>.txt`: the paragraph, unchanged.
- `gold/<id>.json`: its gold graph (`entities`, `relations`).
- `manifest.json`: split and counts of each paragraph.

## Conversion

- Nodes are events (type EVENT: the trigger word, e.g. "binds", "transcription") and
  entities (type ENTITY: the participant phrase as annotated, e.g. "RNA polymerase").
- Event -> entity relations are the participant's role: AGENT, THEME, RESULT, LOCATION,
  SOURCE, DESTINATION, OTHER. Event -> event relations: CAUSES, ENABLES, PREVENTS, and
  PART_OF (ProcessBank's Super: a sub-event is PART_OF the larger process).
  The "-or" variants (one of several alternatives) count as the plain relation.
- Annotated coreference (Coref, Same) and mentions with the same normalised text are
  one node; its name is its longest form, preferring ones that don't start with
  "this", "these", "its"...; the other forms are aliases.
- Pronouns ("it", "they", "which") join their antecedent but are never names or aliases.
  Relations to a pronoun with no antecedent are dropped.
- Negated events (TriggerNot, e.g. "does not leave") and their relations are dropped.
- Relations are deduplicated; ones whose ends became the same node are dropped.

Run the pipeline with the same types (`processbank.yaml` in the repo root):

```yaml
extractor:
  name: llm
  entity_types: [{entity_types}]
  relation_types: [{relation_types}]
evaluation:
  gold_dir: {out}
```
"""


def documents(data: bytes):
    """Yield (split, id, text, ann) from the archive, read in memory."""
    while data[:2] == b"\x1f\x8b":  # the file is gzipped twice
        data = gzip.decompress(data)
    with tarfile.open(fileobj=io.BytesIO(data)) as outer:
        for split, name in SPLITS.items():
            inner = tarfile.open(fileobj=outer.extractfile(f"processbankdata/{name}"), mode="r:gz")
            files = {Path(m.name).name: m for m in inner.getmembers() if m.isfile() and not Path(m.name).name.startswith("._")}
            read = lambda f: inner.extractfile(files[f]).read().decode("utf-8")
            for f in sorted((f for f in files if f.endswith(".ann")), key=lambda f: int(f[1:-4])):
                yield split, f[:-4], read(f[:-4] + ".txt"), read(f)


def pick_name(forms: list[str]) -> str | None:
    plain = [f for f in forms if not f.lower().startswith(DEMONSTRATIVE)]
    return max(plain, key=len, default=None)


def convert(ann: str, dropped: Counter) -> Extraction:
    mentions, negated, rels, groups = {}, set(), [], Groups()
    for line in ann.splitlines():
        f = line.split("\t")
        if line.startswith("T"):
            kind, start = f[1].split(" ")[:2]
            if kind in TYPES:
                mentions[f[0]] = (int(start), TYPES[kind], f[2].strip())
            else:
                negated.add(f[0])
        elif line.startswith("R"):
            label, a, b = f[1].split()[:3]
            a, b = a.split(":")[1], b.split(":")[1]
            if label in COREF:
                groups.union(a, b)
            else:
                rels.append((a, PREDICATES[label], b))
        elif line.startswith("*"):
            label, *ids = f[1].split()
            for a in ids[1:]:
                groups.union(a, ids[0])
    mentions = dict(sorted(mentions.items(), key=lambda m: m[1][0]))
    pronoun = {i for i, (_, _, s) in mentions.items() if normalize(s, strip_determiners=False) in PRONOUNS}
    for i, (_, _, s) in mentions.items():
        if i not in pronoun:
            groups.union(i, ("form", normalize(s, strip_determiners=False) or s))
    ents, names = entities({i: m[1:] for i, m in mentions.items() if i not in pronoun}, groups, pick_name)
    by_group = {groups.find(i): n for i, n in names.items()}
    names.update({i: by_group.get(groups.find(i)) for i in pronoun})
    kept = []
    for a, p, b in rels:
        if a in negated or b in negated:
            dropped["negated event"] += 1
        else:
            kept.append((names.get(a), p, names.get(b)))
    return Extraction(entities=ents, relations=relations(kept, dropped))


def main(out: Path) -> None:
    with urllib.request.urlopen(URL) as r:
        data = r.read()
    docs, dropped = [], Counter()
    for split, doc_id, text, ann in documents(data):
        docs.append((doc_id, text.strip(), convert(ann, dropped), {"split": split}))
    write(out, docs, README)
    print(f"dropped {sum(dropped.values())} relations: {dict(dropped)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processbank"))
