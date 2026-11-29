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
pip install -e .                   # add ".[embeddings]" for the entity linker, ".[embeddings,ontologies]" for ontologies

# Option 2: uv (https://docs.astral.sh/uv/)
uv sync                            # add --all-extras for everything
```

Set `ANTHROPIC_API_KEY` in your environment.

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
| linker | `embedding` (ontologies) | `ontologies` (top level), `ontology_threshold`, `unmatched`, `cache_dir` |
| embedder | `sentence_transformers` | `model`, `device`, `batch_size`, `model_kwargs` |
| ontology | `obo` | `path`, `type`, `prefix`, `root`, `synonym_scopes` |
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
