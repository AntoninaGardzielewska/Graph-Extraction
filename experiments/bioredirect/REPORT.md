# BioREDirect: tuning three pipelines with the Optuna search

2026-12-21. Code: [run.py](run.py) (searches and test), [plot.py](plot.py) (figures).
Raw numbers: [results/](results/). Every trial is also in MLflow (`artifacts/mlflow.db`,
experiment `bioredirect-tuning`).

## Bottom line

- **Haiku alone is the best pipeline**: relation F1 **0.26** on 50 held-out abstracts, against
  0.11 for a co-occurrence baseline that is given the gold entities. It is also the most precise
  at entities (0.57).
- **Low effort beats medium and high** on Haiku, and it is also the cheapest and fastest:
  886 output tokens and 3.9 s per call, against 2,445 tokens and 9.5 s at high. Thinking longer
  made the relations slightly worse.
- **Giving Haiku GLiNER's entities (hybrid) hurts.** Entity precision falls from 0.57 to 0.38,
  and relation F1 from 0.26 to 0.21.
- **GLiNER + GLiREL alone is free but weak at relations** (F1 0.09 at best). Its entities are
  close to Haiku's (F1 0.50 vs 0.57).
- **The whole study cost $0.46 of Haiku**: 454 calls. Answers were cached, so a repeated
  combination cost nothing.
- Two findings about our own setup. The `graph_f1` objective can switch relations off and
  still look best. And our "no patients" policy collides with BioRED's annotation.

## Data

[BioREDirect](https://doi.org/10.1093/bioinformatics/btaf226) (Lai et al., 2025) is 1,000
PubMed abstracts annotated by NLM curators: 6 entity types, 8 predicates, and the direction of
each relation. It is public domain. The team's EDA (`feat/EDA` branch) ranks it as the main
benchmark, because direction has to be read from the text (82%) and 20% of relations cross
sentences. It was built with that branch's `scripts/convert_bioredirect.py` into
`data/bioredirect`.

Following the EDA policy, only abstracts with at least one relation and no undirected relation
are used.

- **Tuning:** 30 abstracts from the dev split.
- **Test:** 50 abstracts from the test split, never seen during tuning. They hold 584 entities
  and 445 relations.

Scoring is the project's exact matcher, as in `graph-extraction eval`:
- names are normalised and aliases count;
- a relation must have the right subject, predicate and object, in the right direction.

## Pipelines and search spaces

Profiler off, paragraph chunker, no linker. All three used BioRED's types and predicates.

| Study | Pipeline | Trials | Searched |
|---|---|---|---|
| local | GLiNER entities → GLiREL relations | 40 | GLiNER threshold 0.2–0.8; GLiREL threshold 0.02–0.6 (log); neighbours only; skip negated |
| plain | Haiku finds entities and relations | 12 | effort low / medium / high |
| hybrid | GLiNER entities → Haiku relations | 24 | effort; GLiNER threshold 0.3 / 0.5 / 0.7 |

Every study also searched the cleanup options `drop_study_details` and `split_qualifiers`. The
search is `graph_extraction.optimization.optimize`, with the TPE sampler, seed 42, and objective
`graph_f1` (typed entities and relations pooled).

![search history](figures/1-search-history.png)

TPE settled quickly: Haiku's three effort levels, and the hybrid's 9 combinations, were all
covered within the trial budget.

## Results on the held-out test set

![test scores](figures/4-test-scores.png)

| Pipeline | Entities P / R / F1 | Relations P / R / F1 | Any-label F1 | Predicate macro F1 | s / abstract | $ / 1,000 abstracts |
|---|---|---|---|---|---|---|
| Local (best graph F1) | 0.42 / 0.62 / 0.50 | 0.10 / 0.02 / 0.03 | 0.03 | 0.01 | 2.2 | 0 |
| Local, tuned for relations | 0.41 / 0.62 / 0.49 | 0.06 / 0.18 / 0.09 | 0.13 | 0.06 | 2.2 | 0 |
| **Haiku alone, low effort** | **0.57** / 0.56 / **0.57** | **0.28** / 0.24 / **0.26** | **0.35** | **0.26** | 4.4 | ≈ 0.72 |
| Hybrid, low effort, GLiNER ≥ 0.5 | 0.38 / **0.64** / 0.48 | 0.19 / 0.24 / 0.21 | 0.28 | 0.22 | 4.9 | ≈ 0.72 |
| Co-occurrence baseline (gold entities) | (gold) | 0.07 / **0.35** / 0.11 | 0.24 | | | |

The baseline is a floor for relations only. It is handed the gold entities and links every two
that share a sentence, in text order, as ASSOCIATION.

## What the search showed

### Haiku: less effort is better here

![Haiku settings](figures/3-haiku-settings.png)

On dev, relation F1 was 0.22 at low effort, 0.18 at medium and 0.19 at high; entity F1 barely
moved (0.56 / 0.56 / 0.54). Effort only adds thinking tokens, and for a short abstract and a
fixed schema the extra thinking didn't help. It costs 2.8× the tokens and 2.4× the wait. Haiku
5.5 defaults to *medium*, so **set `effort: low` in the extractor's `llm` block** for this kind
of text. Keep in mind this is 30 abstracts: low vs high is a difference of about 0.03 relation
F1, which is real on this sample but not large.

### Hybrid: GLiNER's entities pull Haiku down

Given a list of mentions, Haiku relates exactly those. GLiNER's spans are less precise than
Haiku's own entities: more partial names, more wrong types, typing accuracy 0.91 vs 0.97. So
there are more entities to relate, and many are wrong. The hybrid predicts 546 relations against
Haiku's 385, for the same number of correct ones (106 vs 108). GLiNER threshold 0.5 was the
best compromise:
- at 0.3 recall rises but precision drops;
- at 0.7 it misses entities.

The hybrid makes sense when entity recall matters more than precision (it has the best entity
recall, 0.64), or to save LLM calls on texts with fewer than two entities. As a default on
abstracts like these, it doesn't pay.

### Local: GLiREL doesn't fit BioRED's relations

![local settings](figures/2-local-settings.png)

- **GLiNER threshold** has a clear optimum around 0.6–0.65: entity F1 rises from 0.42 to 0.48.
- **GLiREL threshold** trades precision against recall.
  - Below 0.1 it relates almost every pair: relation precision is 0.06, and on test it predicts
    1,417 relations for 445 gold ones.
  - Above 0.5 it predicts nothing.
  - The best relation F1 on dev is 0.098, at 0.09.
- **Neighbours only** lowers relation F1 here (best 0.06 vs 0.10). BioRED relates concepts
  across the whole abstract, not only next to each other.
- The **cleanup toggles** made little difference.

GLiREL is a sentence-level model with generic labels. BioRED's predicates are document-level
and abstract ("positive correlation" between a gene and a disease, often across sentences),
which is a poor fit. GLiREL scored better on our own simple statements earlier ("fish oil
reduces blood viscosity").

### The objective matters: graph F1 can switch relations off

The local study's best trial by `graph_f1` has a GLiREL threshold of 0.40, where it predicts
almost no relations (recall 0.014). Entities make up most of the pooled counts, and every wrong
relation costs precision. So "find good entities, no relations" scores highest. For relation
quality, **optimise `relation_f1`**, or at least check it next to `graph_f1`. The test table
shows both local trials.

### Annotation mismatch: "patients"

BioRED annotates people in a study as ORGANISM_TAXON (human). 475 of its 1,086 ORGANISM_TAXON
entities (44%) are "patient(s)". Our extractor is told to leave study participants out, because
they belong in the source's parameters. That is why Haiku scores only 0.21 on organism taxon,
below the local pipeline (0.34).

The `drop_study_details` toggle can't change this. The rule is in the prompt, so Haiku never
returns "patients" for the cleanup to drop. That's why the toggle had no effect in the Haiku
studies. Our numbers on BioRED are therefore a little pessimistic for ORGANISM_TAXON. That is
by design, not a bug.

![entity types](figures/6-entity-types.png)

Haiku leads on genes (0.73), chemicals (0.56) and cell lines (0.56).

### Predicates

![predicates](figures/5-predicates.png)

The test abstracts use four predicates (one with only 2 relations).
- **ASSOCIATION** is the most common (257) and the hardest (best 0.16). BioRED uses it as a
  catch-all, and the model often picks a correlation instead, or misses it.
- **Positive and negative correlation** reach 0.37–0.50.

### Time and money

![cost](figures/7-cost.png)

Haiku at low effort costs about $0.0007 per abstract, $0.72 per 1,000. The local pipeline is
free but needs 4.4 GB of models, and on this laptop runs at 2.2 s per abstract on the CPU.

## Limits

- **Small samples:** 30 abstracts for tuning and 50 for testing; one seed. Differences under
  about 0.03 F1 shouldn't be read as real. The order Haiku > hybrid > local on relations is
  clear.
- **Exact matching is strict.** A name that differs by one word counts as wrong. Fuzzy scores
  are in `results/test.json` and change little (Haiku relations 0.27 vs 0.26).
- **Undirected relations are left out.** Abstracts with an undirected relation (13% of
  relations) were skipped, so direction is always scored.
- **No linker was tuned.** Within one abstract it has little to merge; across a corpus it would
  matter.
- **Haiku's cached answers** make reruns reproducible but freeze one sample of a
  non-deterministic model.

## Reproduce

```bash
git show origin/feat/EDA:scripts/goldset.py > /tmp/goldset.py
git show origin/feat/EDA:scripts/convert_bioredirect.py > /tmp/convert_bioredirect.py
uv run python /tmp/convert_bioredirect.py data/bioredirect
uv run python experiments/bioredirect/run.py all      # about 1.5 h; Haiku answers cached in out/llm-cache
uv run python experiments/bioredirect/plot.py
```
