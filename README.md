# Automatic knowledge graph extraction from text

Large amounts of information are stored in unstructured text, making it difficult to organize, search, and analyze. 
Knowledge graphs provide a structured representation of information by capturing entities and relationships between them.
The aim of this thesis is to develop and compare methods for automatic knowledge graph extraction from text. 
The methods will be evaluated using publicly available datasets. The specific approaches will be selected during 
the course of the work depending on data availability and computational resources and the primary use case will be
in biomedical domain.

## Install

```bash
pip install "graph-extraction[anthropic,networkx]"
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
| llm | `anthropic` | `model`, `effort`, `client_kwargs` |
| sink | `networkx` | `path` |
| sink | `jsonl` | `path` (stdout if omitted) |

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
