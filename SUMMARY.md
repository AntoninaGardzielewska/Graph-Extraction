# Summary

## Evaluation

`graph-extraction eval config.yaml` runs a pipeline config on a gold set and scores it:

- **Entities**: precision, recall and F1, by concept and also with the type required.
- **Relations**: subject, predicate and object must all match.
- **Breakdowns**: per entity type and per predicate, with micro and macro averages.
- **Typing**: accuracy and a confusion matrix of gold vs. predicted type.

Matching ignores case and punctuation, counts aliases, and matches each gold item at
most once. Relation endpoints resolve through the entity matches, so "ADH" and
"antidiuretic hormone" are the same node. The optional fuzzy mode gives partial credit
for near-miss names and reports its scores next to the exact ones.

The command prints a table and writes a JSON report with per-document scores,
predictions, and FP/FN lists with reasons. Settings go in the config's `evaluation`
section. The code is in `src/graph_extraction/evaluation/`; see README, "Evaluation".

## Data

`data/textbook/` is a hand-annotated gold set: 7 passages from OpenStax textbooks
(CC BY-NC-SA 4.0). It is gitignored.

- `texts/<id>.txt`: the passage
- `gold/<id>.json`: its gold graph (entities with aliases, and relations)
- `manifest.json`: source and word count of each passage
- `README.md`: annotation rules and type lists

| Document | Words | Entities | Relations |
|---|---|---|---|
| bio2e-16-2-trp-operon | 347 | 11 | 15 |
| bio2e-16-2-lac-operon | 518 | 17 | 19 |
| ap2e-17-9-insulin | 476 | 32 | 29 |
| ap2e-17-9-diabetes | 379 | 14 | 13 |
| ap2e-18-5-coagulation | 532 | 30 | 33 |
| ap2e-17-3-posterior-pituitary | 522 | 26 | 26 |
| ap2e-17-3-anterior-pituitary | 461 | 40 | 46 |
| **Total** | **3235** | **170** | **181** |

There are 9 entity types and 14 relation types.
