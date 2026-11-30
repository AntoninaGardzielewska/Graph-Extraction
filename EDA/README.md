# EDA of the gold sets

Exploratory analysis of the five gold sets in `../data/`: what the texts and graphs look
like, how hard they are, and which one fits this project best (see [Ranking](#ranking)).

## Files

| File | What it is |
|---|---|
| `eda.py` | Helpers: `load(name)` reads a set; `doc_table`, `entity_table`, `relation_table` return one row per document, entity or relation; plus the metrics below. |
| `EDA_<set>.ipynb` | One per set (`bioredirect`, `cdr`, `chemdisgene`, `gutbrainie`, `processbank`), all answering the same 24 questions. |
| `EDA_comparison.ipynb` | All sets side by side (question 24). |
| `config.yaml` | The pipeline schema each set is compared with (question 21). |

Notebooks of dropped sets (textbook, biored, redocred, webnlg, regulatome) are in
`../data/_dropped/EDA/`.

## Datasets

| Set | Paper | Data | Licence |
|---|---|---|---|
| bioredirect | [Lai et al., Bioinformatics 2025](https://doi.org/10.1093/bioinformatics/btaf226) | [NCBI FTP](https://ftp.ncbi.nlm.nih.gov/pub/lu/BioREDirect/datasets.zip), [GitHub](https://github.com/ncbi-nlp/BioREDirect) | Public domain (US Government work) |
| cdr | [Li et al., Database 2016](https://doi.org/10.1093/database/baw068) | [NCBI FTP](https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/CDR_Data.zip) | Free for research |
| chemdisgene | [Zhang et al., LREC 2022](https://aclanthology.org/2022.lrec-1.116) | [GitHub](https://github.com/chanzuckerberg/ChemDisGene) (`data/curated`) | CC0 |
| gutbrainie | [Martinelli et al., Findings of EACL 2026](https://arxiv.org/abs/2602.04320) | [GitHub](https://github.com/MMartinelli-hub/GutBrainIE), [challenge page](https://hereditary.dei.unipd.it/challenges/gutbrainie/2025/) | MIT |
| processbank | [Berant et al., EMNLP 2014](https://aclanthology.org/D14-1159/) | [AI2](https://ai2-public-datasets.s3.amazonaws.com/processbankdata/processbankdata.tar.gz) | Research use; texts are from a copyrighted textbook |

Each is converted by `scripts/convert_<set>.py`; its conversion rules are in
`data/<set>/README.md`.

## Running

Build the sets first (`uv run python scripts/convert_<set>.py`). Open a notebook with
the project's `.venv` kernel (`uv sync` installs the dev group: ipykernel, pandas,
matplotlib), or run one headless from the repo root:

```bash
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace EDA/EDA_cdr.ipynb
```

Each takes 30-90 s.

## Method

- **No offsets.** Gold files have names, not positions, so mentions are found again:
  every whole-word, case-insensitive occurrence of an entity's name or aliases.
  Entities never found have no position (under 0.5% of relations in every set).
- **Sentences** are split on `.!?` followed by a capital, digit or bracket, and on newlines.
- **Sentence distance** of a relation is between the closest pair of its ends'
  occurrences, so cross-sentence shares are a **lower bound**.
- **Chunks** are the pipeline's paragraph chunker at 4,000 characters.
- **Graphs** are per document and undirected, isolated entities included.

## Metrics

| Metric | Meaning |
|---|---|
| `technical_token_share` | Share of tokens with digits, inner capitals (mRNA), joined parts (Na+/K+) or 13+ letters: a rough jargon proxy. |
| `entity_char_coverage` | Share of characters inside a found mention. |
| isolated entities | Share of entities in no relation. High means the set annotates every mention of its types, not only related ones, so extracting only connected entities costs recall. |
| `components` / `largest_component_share` | Groups of 2+ linked entities per document; share of entities in the biggest. |
| `largest_shape` | Largest component as `star`, `chain`, `tree` or `mesh` (has cycles). |
| `documented_undirected` | The set says the relation has no direction (BioREDirect lists them per document under `undirected` in its manifest). |
| `reverse_exists` | The same predicate also links the two ends the other way round. |
| direction from text | Share of directed relations whose entity types don't fix the direction: both ends have the same type, or the predicate also links the types the other way round. Only these test whether a model reads direction from the text. |
| `same_chunk` | Both ends of a relation occur in one pipeline chunk. |
| near-duplicate pairs | Entity pairs in one document whose names nest as whole words or share 80%+ tokens. |
| baseline F1 (same sentence) | Link every two entities in one sentence; score unlabelled, undirected pairs. A floor the pipeline should beat. |

## Results

From `EDA_comparison.ipynb` (2026-11-30):

| Set | Docs | Median words | Entities / 100 words | Relations / 100 words | Entity types | Predicates | Across sentences | Direction from text | Undirected | Isolated entities | Baseline F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bioredirect | 1,000 | 248 | 5.2 | 5.0 | 6 | 8 | 20% | 82% | 13% | 29% | 0.38 |
| cdr | 1,000 | 189 | 4.3 | 1.3 | 2 | 1 | 27% | 0% | 0% | 57% | 0.23 |
| chemdisgene | 523 | 231 | 4.6 | 3.2 | 3 | 16 | 23% | 0% | 0% | 39% | 0.32 |
| gutbrainie | 359 | 238 | 6.3 | 3.7 | 13 | 17 | 13% | 16% | 0% | 44% | 0.30 |
| processbank | 200 | 73 | 20.1 | 23.4 | 2 | 11 | 14% | 36% | 0% | 0.4% | 0.47 |

## Ranking

| Rank | Set | Why |
|---|---|---|
| 1 | **bioredirect** | Direction from text in 82% of relations, 20% across sentences, double-annotated by NLM curators, 1,000 documents, a small schema (6 types, 8 predicates) and a published test split (`bc8_test`). Score its 13% undirected relations in either direction. |
| 2 | processbank | Direction from text 36% (event -> event), the most complete gold (almost no isolated entities), closest to the textbook domain. But only 200 short paragraphs, and its entities are events and participants rather than named concepts. |
| 3 | chemdisgene | 23% across sentences, 16 fine-grained predicates, curated by biologists. But the entity types fix every direction (chemical -> gene -> disease). |
| 4 | gutbrainie | Expert-annotated, but small, 13 entity types (some odd, like statistical technique), the most near-duplicate entities, and direction mostly fixed by types (16%). |
| 5 | cdr | Most relations across sentences (27%), but one predicate, direction fixed by types and 57% isolated entities: it tests entity finding more than relations. |

Use **bioredirect** as the main benchmark; add chemdisgene for cross-sentence relations
with fine-grained predicates, and processbank for the textbook domain.
