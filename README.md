# Automatic knowledge graph extraction from text

Large amounts of information are stored in unstructured text, making it difficult to organize, search, and analyze. 
Knowledge graphs provide a structured representation of information by capturing entities and relationships between them.
The aim of this thesis is to develop and compare methods for automatic knowledge graph extraction from text. 
The methods will be evaluated using publicly available datasets. The specific approaches will be selected during 
the course of the work depending on data availability and computational resources and the primary use case will be
in biomedical domain.

## Install

```bash
# Option 1: pip
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .                   # add ".[embeddings]" for the entity linker, ".[ontologies]" for ontologies, ".[gliner]" for GLiNER/GLiREL

# Option 2: uv (https://docs.astral.sh/uv/)
uv sync                            # add --all-extras for everything
```

Set `ANTHROPIC_API_KEY` in your environment.

## Local Ollama

Install Ollama and download a model in PowerShell:

```powershell
ollama pull qwen2.5:7b-instruct
ollama run qwen2.5:7b-instruct "Say hello in one sentence."
curl.exe http://localhost:11434/api/tags
```

Keep Ollama running locally, install the graph output dependency, then run the
starter config:

```powershell
uv sync
uv run graph-extraction resources/configs/ollama.yaml input.txt -v
```

The Ollama provider uses `http://localhost:11434` by default and requests
schema-constrained JSON for extraction. Edit `resources/configs/ollama.yaml` to
choose another model or change the allowed entity and relation types. No API key
or Ollama Python package is required.

## Optimize and evaluate

Starter files are [experiment_001.yaml](./resources/configs/experiment_001.yaml)
and its [small labeled benchmark](./resources/benchmarks/experiment_001.yaml).
The benchmark is a smoke-test example, not a scientifically representative
evaluation set; replace it with your annotated data before drawing conclusions.

Put each experiment's pipeline, benchmark path, objective, search space, MLflow
settings, and output path in one YAML file such as `experiment_001.yaml`.
Labeled benchmark examples live in a separate YAML file referenced by the
experiment:

```yaml
examples:
  - text: TP53 regulates cell growth.
    entities:
      - {name: TP53, type: GENE}
      - {name: cell growth, type: PROCESS}
    relations:
      - {subject: TP53, predicate: REGULATES, object: cell growth}
```

Search-space keys are dotted paths into the pipeline stages; supported
distributions are `int`, `float`, and `categorical`.

```yaml
extractor:
  name: llm
  llm:
    name: anthropic
    model: claude-haiku-5-5
  entity_types: [GENE, DISEASE, PROCESS]
  relation_types: [REGULATES]

linker:
  name: embedding
  threshold: 0.85

sink: networkx

tracking:
  tracking_uri: sqlite:///artifacts/mlflow.db
  experiment_name: biomedical-extraction

optimization:
  dataset: data/biomedical-validation.yaml
  output_config: results/experiment_001.best.yaml
  n_trials: 20
  objective: graph_f1
  direction: maximize
  sampler: tpe
  seed: 42
  study_name: biomedical-extraction
  storage: sqlite:///artifacts/optuna.db # optional; resumes this named study
  search_space:
    extractor.llm.model:
      type: categorical
      choices: [claude-haiku-5-5, claude-sonnet-5-5]
    extractor.max_tokens:
      type: int
      low: 4000
      high: 16000
    linker.threshold:
      type: float
      low: 0.7
      high: 0.98
```

Run the experiment using only its YAML config path. Relative benchmark and
output paths are resolved from the experiment file's directory:

```powershell
uv run graph-extraction-optimize resources/configs/experiment_001.yaml
```

Trials are scored with the same matcher as `graph-extraction eval` (see
[Evaluation](#evaluation)): names are normalised, aliases count (so a mention
the linker renamed to an ontology label still matches the gold name), and the
`evaluation` section's match options (`match: fuzzy`, `use_aliases`,
`require_type`...) apply to both. Every trial keeps the config's `ontologies`
and `evaluation` sections, and so does the saved best config.

The objective is `<kind>_<precision|recall|f1>`, micro-averaged over all
examples, where `<kind>` is:

| Kind | Counts as correct | Eval metric |
|---|---|---|
| `entity` | same concept and type | `entities_typed` |
| `entity_untyped` | same concept, any type | `entities` |
| `relation` | same subject, predicate and object | `relations` |
| `relation_unlabeled` | same subject and object, any predicate | `relations_unlabeled` |
| `graph` | typed entities and relations pooled | |

With `match: fuzzy` the fuzzy scores are used. As in eval, a ratio with a
zero denominator is 0. Keep a separate test set for final evaluation;
repeated tuning against the same benchmark can overfit it.

A worked example on a real gold set is in
[experiments/bioredirect](./experiments/bioredirect/REPORT.md): three pipelines
(local GLiNER + GLiREL, Haiku, and the hybrid) tuned on BioREDirect, with the
figures and what the search found.

Each benchmark YAML contains an `examples` list. Every example needs `text`,
`entities` (`name`, `type`), and `relations` (`subject`, `predicate`, `object`).
The selected search values are written into `optimization.output_config`.
The example uses the optional embedding linker; install it with
`uv sync --extra embeddings` before running that experiment.

## MLflow tracking

CLI runs, Optuna trials, and GUI extractions are tracked in MLflow. The default
tracking store is `sqlite:///artifacts/mlflow.db`; override it in YAML or with
`MLFLOW_TRACKING_URI`. Set `tracking.enabled: false` or `MLFLOW_ENABLED=false`
to disable tracking. Each run records configuration identifiers, counts, and
timing, but does not log input text or extracted graphs.

```yaml
tracking:
  enabled: true
  tracking_uri: sqlite:///artifacts/mlflow.db
  experiment_name: graph-extraction
```

Start the MLflow UI with:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

## Config

```yaml
profiler:                   # optional, default: llm with the extractor's model; "none" switches it off
  name: llm
  max_chars: 8000           # read the start of each source (abstract, methods)

chunker:                    # optional, default: none
  name: paragraphs
  max_chars: 4000

entities:                   # optional, default: none (the extractor finds entities itself)
  name: gliner              # then the extractor only relates the entities GLiNER finds
  labels: [drug, disease, gene, protein]
  threshold: 0.5

extractor:
  name: llm
  llm:                      # optional, default: anthropic
    name: anthropic
    model: claude-haiku-5-5
    effort: low
  entity_types: [GENE, PROTEIN, DISEASE]   # optional; anything else becomes OTHER
  relation_types: [ENCODES, CAUSES]        # optional; other predicates are dropped

linker:                     # optional, default: none (disabled)
  name: embedding
  embedder:                 # optional, default: sentence_transformers
    name: sentence_transformers
    model: cambridgeltl/SapBERT-from-PubMedBERT-fulltext
  threshold: 0.85           # min score to merge a mention into a known entity
  name_weight: 0.6          # score = w*cos(name) + (1-w)*cos(name + context)
  same_type: true           # only merge entities of the same type (OTHER matches any)
  ontology_threshold: 0.78  # min score to link a mention to an ontology concept
  unmatched: merge          # with ontologies: merge (keep, no ID) or drop mentions with no concept

ontologies:                 # optional; turns on the linker and sets entity_types
  - name: obo
    path: http://purl.obolibrary.org/obo/mondo.obo   # file or URL
    type: DISEASE
    prefix: MONDO           # skip terms imported from other ontologies

sink:
  name: networkx
  path: out/graph.graphml   # optional; .graphml, .gexf or .json

expand_abbreviations: true  # optional; "EPA" -> "eicosapentaenoic acid" where a text defines it
```

You can shorten any stage to just its name:

```yaml
extractor: llm
sink: networkx
```

## Use

From the command line:

```bash
graph-extraction examples/config.yaml examples/biology.txt -v
cat notes.txt | graph-extraction config.yaml
```

From Python:

```python
from graph_extraction import Pipeline

with Pipeline.from_config("config.yaml") as p:   # or pass a dict
    graph = p.run(text)                           # a str or a list of str
```

The sink writes its file when the `with` block exits.

## Built-in stages

| Stage | Name | Options |
|---|---|---|
| profiler | `llm` (default) | `llm`, `max_chars`, `weights`, `max_tokens` |
| profiler | `none` | none |
| chunker | `none` | none |
| chunker | `paragraphs` | `max_chars` |
| chunker | `semantic` | `embedder`, `breakpoint_std`, `breakpoint_percentile`, `threshold`, `window`, `max_chars`, `min_chars` |
| entities | `none` (default) | none |
| entities | `gliner` | `model`, `labels`, `threshold`, `max_words`, `device` |
| extractor | `llm` | `llm`, `entity_types`, `relation_types`, `max_tokens`, `split_qualifiers`, `keep_names`, `drop_study_details` |
| extractor | `glirel` | `model`, `relation_types`, `threshold`, `skip_negated`, `neighbours_only`, `split_qualifiers`, `keep_names`, `drop_study_details`, `device` |
| linker | `none` | none |
| linker | `embedding` | `embedder`, `threshold`, `name_weight`, `same_type`, `context_window`, `max_context_chars` |
| linker | `embedding` (ontologies) | `ontologies` (top level), `ontology_threshold`, `unmatched`, `cache_dir` |
| embedder | `sentence_transformers` | `model`, `device`, `batch_size`, `model_kwargs` |
| ontology | `obo` | `path`, `type`, `prefix`, `root`, `synonym_scopes` |
| llm | `anthropic` | `model`, `effort`, `client_kwargs` |
| sink | `networkx` | `path` |
| sink | `jsonl` | `path` (stdout if omitted) |
| sink | `memory` | none; `run()` returns one merged `Extraction` |

## Discovery

`graph-extraction discover` extracts a graph from each of several sources,
merges them, and reports the relation paths that **no single source states**:
source A says a → b, source B says b → c, so a → b → c is new. This is
literature-based discovery (Swanson's "ABC" model). A path that one source
states in full is left out, even if other sources repeat parts of it.

The graph is walked as **undirected**, so every shape of path is found, and
each is labelled with its `shape`:

| Shape | Example | Meaning |
|---|---|---|
| `chain` | a → b → c | a acts on c through b |
| `shared_target` | a → b ← c | a and c both act on b (two drugs that treat the same disease) |
| `common_cause` | a ← b → c | b acts on both a and c (smoking causes lung cancer and bronchitis) |
| `mixed` | a → b ← c → d | a longer path that changes direction more than once |

Only chains get an effect ("may alleviate"): the other shapes link their
ends without one acting on the other. A chain found from its far end is
turned to read forward, and direction-free relations (ASSOCIATED_WITH…) fit
either way. `--directed` follows the arrows only, which finds chains only.

```bash
graph-extraction discover config.yaml a.txt b.txt c.txt            # one file per source
graph-extraction discover config.yaml *.txt --max-hops 3 --directed   # chains only
graph-extraction discover config.yaml *.txt --start-types CHEMICAL --end-types DISEASE
```

It prints the paths and writes a JSON report (default
`out/discovery/<config name>.json`): the merged graph with the sources of
every entity and relation, and each path with its hops, the sources stating
each hop, and the sentence each was taken from.

```python
from graph_extraction import discover

report = discover("config.yaml", {"A": text_a, "B": text_b}, max_hops=3)
for path in report.paths:
    print(path.describe(), path.sources)
# fish oil -REDUCES-> blood viscosity -↑WORSENS-> Raynaud's disease  => may alleviate
```

All sources go through one pipeline, so the linker's memory spans sources:
"p53" in one source and "TP53" in another become the same node (and get the
same ontology ID). Without a linker, entities are matched by name, ignoring
case, punctuation and a leading "the". Linking matters here: a shared entity
named differently in two sources hides every path through it.

The `discovery` section is optional; these are the defaults:

```yaml
discovery:
  max_hops: 2           # longest path in relations, 2-5 (CLI: --max-hops)
  undirected: true      # every shape; false follows arrows only, chains only (CLI: --directed)
  symmetric_predicates: [ASSOCIATED_WITH, CORRELATED_WITH, INTERACTS_WITH, RELATED_TO,
    LINKED_TO, COOCCURS_WITH, COEXPRESSED_WITH, SIMILAR_TO, BINDS, BINDS_TO]
                        # no direction: they fit a chain either way
  minimal: true         # skip paths that only extend a shorter cross-source path (CLI: --all-paths)
  start_types: null     # only paths starting at these entity types (CLI: --start-types)
  end_types: null       # only paths ending at these entity types (CLI: --end-types)
  limit: 1000           # most paths reported (CLI: -n)
  min_source_score: 0   # leave out relations only sources scoring below this state
  output: null          # report path (CLI: -o)
```

`minimal` keeps each path that joins sources once: in a -A-> b -A-> c -B-> d
-B-> e it reports b → c → d, not also a → b → c → d → e. Each path's
**strength** is that of its weakest hop (see [Sources and evidence](#sources-and-evidence)).
A path through a disputed relation is flagged **disputed**; one through the
weaker side of a dispute is still reported, flagged **contradicted by stronger
evidence**, and listed last. Otherwise paths are sorted by length, then by
strength. The web GUI has a **Discover** tab for the same thing
(gui/README.md).

**Effect.** Each path gets the direction of effect its chain suggests, from
the signs of its hops (see [Qualifiers](#qualifiers)): fish oil REDUCES (−)
blood viscosity, and *high* blood viscosity WORSENS (+) Raynaud's disease, so
fish oil **may alleviate** Raynaud's (− × + = −). Paths ending at a disease or
phenotype read "may alleviate" / "may worsen", others "may decrease" / "may
increase"; a hop with no known sign (PART_OF, ABNORMAL states, negations)
leaves the effect empty. The effect is a hypothesis built from the sign of
each claim, not a finding: dose, size of effect and other pathways can change
it.

## Insights: bottlenecks, connectors, consensus

Besides paths, `discover` reports what the merged graph says about the state
of knowledge (`report.insights`, printed after the paths, and in the JSON
report). Arrow direction is ignored here.

| Insight | What it is | Use it to |
|---|---|---|
| Knowledge clusters | Groups of entities the sources relate densely to each other (Louvain communities, edges weighted by how many sources state them) | See which fields or topics the sources cover |
| **Bottlenecks** | Two clusters joined by a single relation (`max_links`, default 1), or one relation whose removal splits the graph ("the only route"). Marked when one source alone states it | Find where knowledge is thin: the sources say a lot inside each area and little about how they connect. Worth a literature search or an experiment |
| Unconnected areas | Clusters with no relation at all to the rest | Spot topics the sources never link |
| Key connectors | Entities on many shortest routes between others (betweenness centrality), with how many clusters they touch | Find the concepts that tie the areas together |
| Best-supported relations | Relations stated by several sources, most first; and how many rest on a single source | Separate consensus from one-off claims |
| Disputes | Pairs that sources relate with opposite effects (see "Sources and evidence") | Review contradictions |

```
1 bottleneck (areas joined by little evidence; worth investigating)
  raynaud's disease, vasospasm, blood viscosity (+2)  <->  atherosclerosis, fish oil, triglycerides (+1)
      only via fish oil -REDUCES-> blood viscosity [1 source]  (a bridge: the only route)
```

Tune it in the config:

```yaml
discovery:
  insights:
    min_cluster_size: 3   # smaller groups aren't areas of knowledge
    max_links: 1          # clusters joined by at most this many relations are a bottleneck
    resolution: 1.0       # higher: more, smaller clusters
    top_connectors: 10
    top_consensus: 20
```

From Python, `analyze_graph(graph)` works on any `SourceGraph`.

## Sources and evidence

Every input is a **source**: a file on the command line (named after the
file), each text given to `discover`, or `{name: text}` passed to
`Pipeline.run`. Before extraction, the **profiler** reads each source once and
records its study parameters. They describe the study, not its subject, so
they stay with the source and never become graph nodes:

| Text says | Goes to |
|---|---|
| "Fish oil reduced blood viscosity" | the graph: fish oil -REDUCES-> blood viscosity |
| "…in 240 patients with Raynaud's disease" | the source: sample size 240, population; the graph keeps Raynaud's disease |
| "randomised, double-blind, placebo-controlled, 12 weeks" | the source only |
| "p < 0.01", "95% CI" | the source's extras, never nodes |

The extractor is told so, and drops what the model still emits: bare numbers,
percentages, statistics, counts ("200 patients", "12 weeks"), study roles
("patients", "placebo group", "the study"); "patients with X" becomes X
(`drop_study_details: false` keeps them).

**Parameters.** `design` (meta_analysis, systematic_review, rct, cohort,
case_control, cross_sectional, case_series, case_report, animal, in_vitro,
narrative_review, textbook, other), `sample_size`, `control_size`, `species`,
`population`, `randomized`, `blinding`, `controlled`, `duration`, `year`, and
for lab work `cell_line`, `replicates` and `dose`, plus free `extras`. Every
value must come with a quote from the text: a value whose quote isn't in the
text, or a number missing from its quote, is dropped and listed under the
source's `rejected`. A source the model can't profile gets no parameters and
a warning, not a failed run. The profiler costs one LLM call per source; set
`profiler: none` to skip it (every source then weighs 1).

**Score.** A source's weight is its design × a size factor × rigour bonuses,
with the steps kept in `breakdown` ("rct 4 × n=240 ×2.19 × randomized ×1.2 ×
double-blind ×1.2 × controlled ×1.1 = 13.9"):

| Design | Weight | | Factor | Value |
|---|---|---|---|---|
| meta_analysis, systematic_review | 5 | | size | 1 + log10(n) / 2, at most 3 |
| rct | 4 | | randomized | ×1.2 |
| cohort | 3 | | double / single blind | ×1.2 / ×1.1 |
| case_control | 2.5 | | controlled | ×1.1 |
| cross_sectional | 2 | | | |
| animal | 1.5 | | | |
| case_series, case_report, in_vitro, narrative_review, textbook, other | 1 | | | |

Change them with the profiler's `weights`, e.g. `{design: {rct: 5}, randomized: 1.3}`.

**Strength and disputes.** A relation's `strength` is the summed score of the
sources stating it, so independent confirmation adds up. Two relations
between the same subject and object with opposite effects (REDUCES vs
INCREASES, see [Qualifiers](#qualifiers)) are both kept and marked
`disputed`; the side with more strength `prevails`, unless they are within
20% of each other (a draw). Nothing is removed: a contradiction is
information too.

**Outputs.** Entities and relations list their `sources`. The NetworkX sink
adds `sources` (joined with `|`), `strength`, and `disputed`/`prevails` where
they apply to edges, and the source table (parameters, score, breakdown,
rejected values) as the graph attribute `sources` (JSON). The memory sink's
`Extraction` has `sources`; the JSONL sink writes `{"source": {...}}` lines
before each source's extractions. The CLI prints each source's parameters.

## Qualifiers

Sources describe the same thing in different states: "fish oil reduces
blood viscosity", "*high* blood viscosity worsens Raynaud's disease". If the
state stays in the name, "high blood viscosity" is a different node and the
path between the two sources is lost. So entity names are kept bare and the
state goes on the relation, as `subject_qualifier` / `object_qualifier`:
`INCREASED`, `DECREASED` or `ABNORMAL` (other values are kept as written).

```
blood viscosity -WORSENS-> Raynaud's disease   subject_qualifier: INCREASED
```

The LLM is asked to do this (the schema and prompt describe both fields), and
the extractor fixes what it misses (`split_qualifiers: true`, the default):

| Model output | After cleanup |
|---|---|
| entity "High blood viscosity" | entity "blood viscosity" (alias "High blood viscosity"), qualifier INCREASED on its relations |
| "elevated levels of triglycerides" | "triglycerides", INCREASED |
| predicate `ASSOCIATED_WITH_INCREASED` | `ASSOCIATED_WITH`, object INCREASED |
| `B CAUSED_BY A`, `B TREATED_BY A` | `A CAUSES B`, `A TREATS B` (common passives turned around) |
| "low-density lipoprotein", "high grade glioma", "low back pain" | unchanged: the word is part of the concept |

Add names that must never be split with `keep_names: [...]` on the extractor.
Relations with different qualifiers are different statements (separate edges
in every sink; NetworkX keys them `WORSENS|INCREASED|`). Evaluation ignores
qualifiers and compares subject, predicate and object as before; the original
names are kept as aliases, so a gold name such as "elevated triglycerides"
still matches the bare "triglycerides" node.

The **sign** of a relation is whether more subject means more object: +1 for
CAUSES, INCREASES, WORSENS..., −1 for REDUCES, INHIBITS, TREATS..., times −1
for a DECREASED qualifier ("low X causes Y" is −1). ASSOCIATED_WITH has a sign
only with a qualifier ("associated with increased Y" is +1). A verb that
already states which way the object changes (REDUCES, INCREASES, INHIBITS…)
takes no object qualifier: one that repeats it ("reduces" + DECREASED) is
dropped by the extractor and ignored in signs, one that contradicts it leaves
the sign unknown. Discovery multiplies the signs along a path to get its
effect.

## Entities first: GLiNER and GLiREL

An LLM extractor does several jobs in one call. With the `gliner` extra
(`pip install -e ".[gliner]"`), some of them can be done by small local
models and rules instead:

| Job | `extractor: llm` alone | `entities: gliner` + `extractor: llm` | `extractor: glirel` |
|---|---|---|---|
| Find and type entities | LLM | GLiNER | GLiNER (added by default) |
| Relations and their verb | LLM | LLM, between the given entities | GLiREL, within a sentence |
| Direction, passives | LLM + rules | LLM + rules | rules (first named is the subject; "is caused by" turns it) |
| Denied statements ("did not reduce") | LLM | LLM | NegEx-style rules |
| Qualifiers ("high X") | LLM + rules | LLM + rules | rules |
| Study details out of the graph | LLM + rules | LLM + rules | rules |
| Abbreviations ("EPA") | pipeline rule (Schwartz–Hearst), for every extractor | | |
| Cost | LLM call per chunk | shorter LLM answers | none, runs offline |

**Hybrid** (`entities: gliner` with the LLM extractor): GLiNER finds the
entities, with exact spans, and the LLM is given the list and only finds the
relations between them. Names come out the same every run, which helps
linking, and the answer is shorter.

**Local** (`extractor: glirel`): GLiREL scores how well each predicate in
`relation_types` fits each pair of entities in a sentence. It names the verb
well but barely tells the two directions apart and often prefers the wrong
pair, so rules decide: the entity named first is the subject unless the
sentence is passive between them, only neighbouring entities are related
(entities listed together, "A and B inhibit C", count as one), denied
statements are skipped, and a state word before an entity becomes its
qualifier. Its scores are low; the default `threshold` is 0.1. It is a
baseline to compare against the LLM: it misses relations across sentences
and "A lowers B and prevents C" (A to C).

```yaml
entities: gliner            # model: Ihor/gliner-biomed-base-v1.0 by default
extractor:
  name: glirel              # model: jackboyla/glirel-large-v0
  relation_types: [TREATS, CAUSES, REDUCES, INCREASES, INHIBITS, WORSENS]
sink: networkx
```

The models are downloaded from Hugging Face on first use (about 0.8 GB for
GLiNER-BioMed base; about 2.7 GB for GLiREL, which also fetches its
DeBERTa-v3-large base model). Each is loaded once per process. With ontologies, their types become
GLiNER's labels.

## Semantic chunking

`chunker: semantic` splits where the topic changes instead of at a fixed size,
so related sentences reach the extractor together (fewer relations lost at a
chunk boundary). It needs the `embeddings` extra.

```yaml
chunker:
  name: semantic
  embedder: sentence_transformers   # a general model; default all-MiniLM-L6-v2
  breakpoint_std: 1.0               # split where a shift is > mean + 1 std of this text's shifts
  # breakpoint_percentile: 90       # or: split at the top 10% of shifts
  # threshold: 0.1                  # or: split wherever similarity drops below this (model-dependent)
  window: 1                         # sentences per side in each compared block, beyond the adjacent one
  max_chars: 4000                   # hard limit; longer chunks are cut at their biggest shift
  min_chars: 100                    # shorter chunks (fragments) merge into the more similar neighbour
```

Every sentence is embedded once. At each gap between sentences, the mean
embedding of the block before it is compared with the block after it (as in
TextTiling); a large cosine distance means a topic shift. The default rule
splits at shifts that are unusually large for that document, so it finds as
many boundaries as the text has topics. The percentile rule always splits a
fixed share of gaps, which can miss boundaries in short texts. `threshold`
uses the same cut-off for every text, but similarity values depend on the
model (all-MiniLM-L6-v2 gives unrelated sentences similarities around 0–0.1
and related ones 0.4–0.6).

## Entity linking

Chunks are extracted independently, so one entity can appear under several
names ("TP53", "p53", "tumor protein p53"). The `embedding` linker embeds each
entity's name, and its name together with the sentences of the chunk that
mention it, and compares them with the entities seen so far. A mention that
scores at least `threshold` is merged: its name is rewritten to the canonical
name everywhere (relations included) and kept in the entity's `aliases`
(a `|`-joined node attribute in the NetworkX sink). Otherwise it becomes a new
entity. State is kept across chunks and `run()` calls.

## Ontologies

List ontologies at the top level of the config and the linker maps mentions to
their concepts: a mention that equals a label or EXACT synonym (ignoring case),
or else scores at least `ontology_threshold` (default 0.78) against a concept, is renamed to
the concept label and gets its ID (`Entity.id`, node attribute `ontology_id`).
Concepts are scored by their best label/synonym and by `"label: definition"`
against the mention's context. Each ontology has one entity `type`, and
`same_type` keeps e.g. genes from linking to diseases.

With ontologies configured:

- the linker defaults to `embedding` (`linker: none` is an error);
- the extractor's `entity_types` default to the ontologies' types, unless set;
- `unmatched: merge` keeps mentions with no concept (no ID, merged with each
  other as above); `unmatched: drop` removes them and their relations.

Ontology embeddings are computed once per ontology file and embedding model and
cached in `~/.cache/graph_extraction` (`cache_dir`; `null` disables it). The
first run on a large ontology takes a while; use `prefix` and `root` to keep
only what you need. Everything is held in memory, which is fine up to a few
hundred thousand names (MONDO, HPO, GO) but not UMLS-sized vocabularies.

Useful OBO Foundry ontologies (`http://purl.obolibrary.org/obo/<id>.obo`):

| Ontology | Type | `prefix` |
|---|---|---|
| `mondo` | DISEASE | `MONDO` |
| `hp` (root `HP:0000118`) | PHENOTYPE | `HP` |
| `go` | BIOLOGICAL_PROCESS etc. (use `root`) | `GO` |
| `chebi` (large; try `chebi_lite`) | CHEMICAL | `CHEBI` |
| `uberon` | ANATOMY | `UBERON` |
| `cl` | CELL_TYPE | `CL` |

## Evaluation

`graph-extraction eval` runs a config over a gold set and scores the output.
A gold set is a directory with `texts/<id>.txt`, `gold/<id>.json` (an
`Extraction`) and optionally `manifest.json` (a list of `{"id", "split", ...}`),
like `data/textbook/`, `data/cdr/`, `data/processbank/` or `data/redocred/`.

### Gold sets

The gold sets are not in git. Each script below downloads the original corpus and
writes it to `data/<set>/`, with a README giving its conversion rules:

```bash
uv run python scripts/convert_bioredirect.py
uv run python scripts/convert_dimbre.py
uv run python scripts/convert_pathwaycuration.py
uv run python scripts/convert_processbank.py
uv run python scripts/convert_regulatome.py
```

| Set | Documents | Source | Licence |
|---|---|---|---|
| `bioredirect` | 1,000 | [Lai et al. 2025](https://doi.org/10.1093/bioinformatics/btaf226) | Public domain |
| `dimbre` | 195 | [Hong et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12089768/) | None stated: research use |
| `pathwaycuration` | 350 | [Pyysalo et al. 2015](https://doi.org/10.1186/1471-2105-16-S10-S2) | CC BY-SA 3.0 |
| `processbank` | 200 | [Berant et al. 2014](https://aclanthology.org/D14-1159/) | Research use (textbook texts) |
| `regulatome` | 2,521 | [Nastou et al. 2024](https://doi.org/10.1093/database/baae095) | CC BY 4.0 |

Each set has a config in `resources/configs/<set>.yaml` with its entity types and predicates:

```bash
graph-extraction eval resources/configs/bioredirect.yaml
```

```bash
graph-extraction eval config.yaml                        # all documents
graph-extraction eval config.yaml -d bio2e-16-2-trp-operon -o out/trp.json -v
graph-extraction eval cdr.yaml -g data/cdr -s test       # another gold set, test split only
graph-extraction eval cdr.yaml -g data/cdr -s dev -n 20  # a random sample of 20 dev documents
```

Each gold set has its own entity types and predicates, so use one config per
gold set with the extractor restricted to them (each `data/<set>/README.md`
gives the config). When a gold set has several splits and none is chosen, all
are scored and a warning is logged; report test-split numbers and tune on the
dev or train split.

It prints a summary table and writes a JSON report (default
`out/eval/<config name>-<gold set>[-<split>].json`) with aggregate and per-document metrics, each
document's prediction, and its matches, false positives and false negatives,
each FP labelled with a reason (`duplicate`, `wrong_predicate`, `reversed`...).

```python
from graph_extraction import evaluate, score

report = evaluate("config.yaml", match="fuzzy")    # keywords override the config
report.exact.relations.f1, report.documents[0].relations.false_negatives
score(gold, predicted).exact.entities              # pure, two Extractions, no LLM
```

Each document gets a fresh pipeline built with `Pipeline.from_config`, so the
linker's state never carries over. The configured sink is swapped for
`memory`, so nothing is written.

The `evaluation` section is optional; these are the defaults:

```yaml
evaluation:
  gold_dir: data/textbook   # relative to the working directory (CLI: -g)
  split: null               # manifest split, e.g. test; null = all (CLI: -s)
  documents: null           # list of ids; null = all (manifest order) (CLI: -d)
  limit: null               # score a random sample of this many documents (CLI: -n)
  seed: 0                   # of that sample (CLI: --seed)
  output: null              # report path; the CLI then uses out/eval/<config>-<gold set>[-<split>].json
  match: exact              # exact | fuzzy
  fuzzy_threshold: 0.8      # min token overlap in fuzzy mode
  case_insensitive: true
  strip_determiners: true   # "the chromosomes" matches "chromosomes"
  use_aliases: true         # match aliases as well as names
  require_type: false       # relation endpoints must have the gold type too
```

**Metrics.** Every predicted item is a TP or an FP, and every unmatched gold
item is an FN; precision, recall and F1 follow (0 when undefined).

- `entities`: same concept. `entities_typed`: same concept and type.
- `relations`: same subject, predicate and object, both endpoints resolved to gold entities.
- `relations_unlabeled`: same subject and object, any predicate (direction
  still counts). Each subject-object pair counts once, however many predicates
  it has in the gold or the prediction, so it shows whether the edge was found
  apart from how it was labelled.
- `entity_types` / `predicates`: per-label scores with micro (summed counts)
  and macro (unweighted mean) averages. Macro averages over the gold labels
  only; labels only the prediction uses (such as `OTHER`) are listed with
  their FPs but don't lower it. Per type is typed, so its micro equals
  `entities_typed`.
- `typing`: accuracy and a gold × predicted type confusion matrix over the matched entities.
- Aggregates sum the counts over documents (micro).

**Matching.** Names are compared after normalisation: NFKC, punctuation
(hyphens, en dashes, quotes, brackets) to spaces, whitespace collapsed, case
folded, and one leading determiner (the, a, an, this, that, these, those, its,
their) dropped when a word is left. A prediction matches a gold entity when any of its names or aliases
equals any gold name or alias. Each gold item matches at most once, in
prediction order, so later duplicates are FPs. Relation endpoints resolve
through the entity alignment: "ADH" and "antidiuretic hormone" are the same
node, duplicates included. Types and predicates are compared in
UPPER_SNAKE_CASE.

**Fuzzy mode** (`match: fuzzy`) gives partial credit. A prediction with no
exact match can match a gold name or alias when their token overlap,
2·common / (|a| + |b|), is at least `fuzzy_threshold`: "trp repressor
protein" / "trp repressor" is 0.8. One name merely containing the other is
not enough ("insulin" / "insulin receptor" is 0.67, a different
concept). Exact matches are assigned first, then fuzzy candidates
from the best score down. The exact and fuzzy scores are reported side by
side, and fuzzy matches are marked `"match": "fuzzy"` in the report so you can
check them by hand.

## Custom stages

```python
from graph_extraction import register
from graph_extraction.stages.sink.base import Sink

@register("sink", "print")
class PrintSink(Sink):
    def write(self, ex):
        print(ex)
```

Import the module before you build the pipeline, then use `sink: print` in the config.

Tools that build configs (the GUI's pipeline editor, `graph_extraction.core.catalog`)
describe a block from its code: the constructor gives each option's type and
default, the `Args:` section of the class docstring its description. A block
that needs optional packages says so, so it can be shown as unavailable
instead of failing at run time:

```python
@register("extractor", "gliner")
class GLiNERExtractor(Extractor):
    """Zero-shot NER with GLiNER-BioMed.

    Args:
        model: Hugging Face model name.
        threshold: minimum entity score.
    """

    requires = ("gliner",)   # modules that must be importable
    extra = "gliner"         # the package extra that installs them
```

## Develop

```bash
uv sync --all-extras
uv run pytest
```
