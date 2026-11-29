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
pip install -e .                   # add ".[embeddings]" for the entity linker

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

The objective is selectable from `entity_precision`, `entity_recall`,
`entity_f1`, `relation_precision`, `relation_recall`, `relation_f1`,
`graph_precision`, `graph_recall`, and `graph_f1`. Graph metrics micro-average
exact matches across entity `(name, type)` pairs and relation
`(subject, predicate, object)` triples. Keep a separate test set for final
evaluation; repeated tuning against the same benchmark can overfit it.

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
chunker:                    # optional, default: none
  name: paragraphs
  max_chars: 4000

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

sink:
  name: networkx
  path: out/graph.graphml   # optional; .graphml, .gexf or .json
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
| chunker | `none` | none |
| chunker | `paragraphs` | `max_chars` |
| extractor | `llm` | `llm`, `entity_types`, `relation_types`, `max_tokens` |
| linker | `none` | none |
| linker | `embedding` | `embedder`, `threshold`, `name_weight`, `same_type`, `context_window`, `max_context_chars` |
| embedder | `sentence_transformers` | `model`, `device`, `batch_size`, `model_kwargs` |
| llm | `anthropic` | `model`, `effort`, `client_kwargs` |
| sink | `networkx` | `path` |
| sink | `jsonl` | `path` (stdout if omitted) |

## Entity linking

Chunks are extracted independently, so one entity can appear under several
names ("TP53", "p53", "tumor protein p53"). The `embedding` linker embeds each
entity's name, and its name together with the sentences of the chunk that
mention it, and compares them with the entities seen so far. A mention that
scores at least `threshold` is merged: its name is rewritten to the canonical
name everywhere (relations included) and kept in the entity's `aliases`
(a `|`-joined node attribute in the NetworkX sink). Otherwise it becomes a new
entity. State is kept across chunks and `run()` calls.

The linker looks up candidates in a `CandidateIndex`
(`stages/linker/index.py`). The built-in index grows from the entities seen so
far. An ontology or knowledge base (UMLS, HGNC, MONDO...) can plug in as
another index so mentions link to concept IDs; the ontology gives the linker a
target, it does not replace it.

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

## Develop

```bash
uv sync --all-extras
uv run pytest
```
