# EDA of the gold sets

What the five gold sets in `../data/` look like and which fits best. They are used only for
evaluation: every document is scored, splits don't matter. Bottom line: [Ranking](#ranking).

## Files

- `eda.py`: helpers. `load(name)` reads a set; `doc_table`, `entity_table`, `relation_table`
  give one row per document, entity or relation.
- `EDA_<set>.ipynb`: one per set, the same 24 questions.
- `EDA_comparison.ipynb`: all sets side by side.

## Tested sets

14 sets were analysed; 5 are kept (below):

- cdr, chemdisgene, drugprot: entity types fix every direction (cdr also has one predicate).
- gutbrainie: types fix 84% of directions.
- cancergenetics: few relations from its events, 62% isolated entities.
- biored: superseded by bioredirect (the same data plus direction).
- textbook, redocred, webnlg: dropped earlier - AI generated or biology unrelated.

## Running

Build a set with `uv run python scripts/convert_<set>.py`, then open a notebook with the
`.venv` kernel or run it headless from the repo root. `.venv` is a Linux venv: run from WSL.

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace EDA/EDA_comparison.ipynb
```

## Datasets

| Set | Docs | Median words | Source | Licence |
|---|---|---|---|---|
| bioredirect | 1,000 | 248 | [Lai et al. 2025](https://doi.org/10.1093/bioinformatics/btaf226), [data](https://github.com/ncbi-nlp/BioREDirect) | Public domain |
| dimbre | 195 | 289 | [Hong et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12089768/), [data](https://github.com/ScienceNLP-Lab/DiMB-RE) | None stated: research use |
| pathwaycuration | 350 | 206 | [Pyysalo et al. 2015](https://doi.org/10.1186/1471-2105-16-S10-S2), [data](https://github.com/openbiocorpora/bionlp-st-2013-pc) | CC BY-SA 3.0 |
| processbank | 200 | 73 | [Berant et al. 2014](https://aclanthology.org/D14-1159/), [data](https://ai2-public-datasets.s3.amazonaws.com/processbankdata/processbankdata.tar.gz) | Research use (textbook texts) |
| regulatome | 2,521 | 187 | [Nastou et al. 2024](https://doi.org/10.1093/database/baae095), [data](https://zenodo.org/records/10808330) | CC BY 4.0 |

Download and conversion details are in `scripts/convert_<set>.py` and `data/<set>/README.md`.

## Results

From `EDA_comparison.ipynb` (2026-12-02):

| Set | Predicates in use | Direction from text | Across sentences | Undirected | Isolated entities | Near-duplicates / doc | Baseline F1 | Relations kept |
|---|---|---|---|---|---|---|---|---|
| bioredirect | 3.3 of 8 | 82% | 20% | 13% | 29% | 0.5 | 0.38 | 5,177 (44%) |
| dimbre | 7.6 of 13 | 29% | 8% | 9% | 45% | 6.6 | 0.21 | 1,608 (46%) |
| pathwaycuration | 7.8 of 22 | 89% | 2% | 22% | 47% | 2.3 | 0.30 | 811 (27%) |
| processbank | 6.9 of 11 | 36% | 14% | 0% | 0.4% | 0.9 | 0.47 | 3,472 (100%) |
| regulatome | 8.9 of 42 | 95% | 2% | 34% | 48% | 0.7 | 0.38 | 2,590 (21%) |

- **Predicates in use**: exp(entropy) of the predicate mix. 8 listed with 3 covering 96% is about 3.
- **Direction from text**: share of directed relations whose entity types don't fix the
  direction (same type at both ends, or the predicate links the types both ways).
- **Across sentences**: the closest mentions of the two ends are in different sentences (a lower bound).
- **Isolated entities**: in no relation. High means the gold annotates every mention, so
  extracting only connected entities costs recall.
- **Near-duplicates**: entity pairs in one document whose names nest or share 80%+ tokens (HOMA / HOMA IR).
- **Baseline F1**: link every two entities in a sentence, scored unlabelled and undirected. A floor to beat.
- **Relations kept**: after our policy of dropping documents with an undirected relation or none.

Gold has no offsets, so mentions are found again as whole-word, case-insensitive matches of
names and aliases. Sentences split on `.!?` before a capital, digit or bracket, and on
newlines; chunks are the pipeline's paragraph chunker at 4,000 characters.

## Ranking

| Rank | Set | Tests | But |
|---|---|---|---|
| 1 | **bioredirect** | Direction from text (82%) *and* relations across sentences (20%); densest, cleanest gold; most relations kept | Only about 3 predicates in use |
| 2 | **regulatome** | Most predicates in use (9), direction from text 95% | 98% within one sentence; policy keeps 21% of relations |
| 3 | dimbre | Only long documents (28 span several chunks), 18 relations per document | Types fix 71% of directions; most near-duplicates; no relation crosses chunks |
| 4 | pathwaycuration | 8 predicates in use, direction from text 89% | 98% within one sentence; policy keeps 130 of 350 documents |
| 5 | processbank | Most complete gold; closest to the textbook domain | 200 short paragraphs; entities are events, not named concepts; baseline already 0.47 |

Use **bioredirect** as the main benchmark, **regulatome** for predicates and direction, and
**dimbre** for long documents; add pathwaycuration and processbank as extra checks.
