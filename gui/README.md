# Graph Extraction GUI

An optional web UI for `graph-extraction`. Build a pipeline from blocks, write text, press **▶ Extract**, and explore the resulting knowledge graph.

The GUI is an addon. It installs the package from the repo root as an ordinary dependency and never changes it. It adds its own `json` sink through the package's registry (`backend/app/json_sink.py`).

## Run with Docker

Put your key in the repo-root `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Then, from this folder:

```bash
docker compose up --build
```

Open http://localhost:8080. To use a different port, run `GUI_PORT=3000 docker compose up`.

The image includes the package's optional extras, so every block works: the
semantic chunker, the embedding linker and its embedders, ontologies, and
GLiNER/GLiREL (this adds CPU-only PyTorch, about 1 GB). For a smaller image without them, where
those blocks are greyed out:

```bash
GUI_EXTRAS= docker compose up --build
```

Downloaded models (embeddings, GLiNER, GLiREL) and ontology embeddings are kept in `gui/cache/`,
so they are fetched or computed once, not on every restart. The repo's `data/`
folder is mounted read-only at `/data`: in an ontology block, use paths like
`/data/ontologies/mondo.obo`.

## Run locally for development

```bash
# backend (terminal 1)
cd gui/backend
set -a; source ../../.env; set +a
uv run uvicorn app.main:app --reload --port 8000

# frontend (terminal 2)
cd gui/frontend
npm install
npm run dev        # http://localhost:5173, proxies /api to :8000
```

The backend installs the package in editable mode, so edits under `src/` take effect after uvicorn reloads.

GUI extraction runs are logged to MLflow without storing the submitted text or
graph output. Docker Compose persists the SQLite tracking database in
`gui/mlflow/`; set `MLFLOW_TRACKING_URI` or `MLFLOW_EXPERIMENT_NAME` to override
the defaults. To inspect GUI runs from the repository root, start:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///gui/mlflow/mlflow.db --port 5001
```

## Pipeline

The **Pipeline** tab is where you set up what Extract and Discover run. It
shows the pipeline as blocks from top to bottom, Text → Source profiler →
Chunker → Entity finder → Extractor → Linker → Graph, and every block the package has, in a palette on the left.

| Action | Result |
|---|---|
| Drag a block from the palette onto a slot | Use it there (only matching slots light up) |
| Click a block in the palette | Put it in its usual slot (an LLM into the extractor, an ontology into the linker) |
| Click a block in the pipeline | Edit its options on the right; descriptions come from the code |
| ✕ on a block | Switch the stage off (profiler, chunker, entity finder, linker), go back to the default (nested blocks), or remove it (ontologies) |
| Reset pipeline | Back to the default pipeline |

The **Source profiler** at the top reads each source once for its study
parameters (design, sample size, blinding…); its language model is the
extractor's unless you drop another one into it, and `none` switches it off.
The **Entity finder** is off by default. Put `gliner` there and the LLM
extractor only finds relations between the entities GLiNER found; swap the
extractor for `glirel` and nothing calls an LLM (switch the profiler off too,
or it still uses one). Blocks nest: the extractor holds its language model, the embedding linker its
embedder and ontologies. Every change is checked by the backend without loading
any model (unknown or missing options, blocks whose extra isn't installed,
ontologies without a linker that takes them); problems are listed and Extract
and Discover won't run until they're fixed. The pipeline is remembered in this
browser.

The palette shows what you have: **in use** marks blocks in the pipeline,
**needs …** blocks whose extra isn't installed here. **Ideas** are blocks worth
adding to the package (scispaCy, an HGNC gene loader, a trained relation
model…), listed in `backend/app/ideas.json`. A block you add to the package
appears in the palette by itself: its options are read from its constructor
and the `Args:` section of its docstring.

## Available models

The model suggestions in a language-model block come from `backend/app/models.json`. Each entry has
a unique `id`, display `label`, registered `provider`, provider model ID, and
optional `efforts` and `provider_options`. The `default_model` field selects
the initial choice. The backend uses the selected entry to construct the
provider, so adding another model from an already registered provider only
requires adding an entry here.

The catalogue includes an Ollama example. Local development uses its
`http://localhost:11434` default. Docker Compose sets `OLLAMA_BASE_URL` to
`http://host.docker.internal:11434` so the backend can reach Ollama on the host;
override that environment variable if Ollama is running elsewhere.

## Using the graph

| Action | Result |
|---|---|
| ⌘/Ctrl + Enter | Run the extraction |
| "Add to current graph" | Merge the new run into the existing graph instead of replacing it |
| Drag a node | Move it and pin it in place (dashed outline) |
| Right-click a node | Unpin it |
| Click a node | Highlight its neighbours and show its relations in the side panel |
| Hover | Temporarily focus a node |
| Scroll / drag background | Zoom / pan |
| Search box | Fade everything that doesn't match |
| Layout sliders | Change link distance and repulsion live |
| Download JSON | Save the current graph |

## Discover paths across sources

The **Discover** tab (switch in the panel header) takes two to ten sources,
such as articles. It extracts a graph from each, merges them, and lists the
paths that **no single source states**: a → b in one source and b → c in
another. Paths a single source states in full are left out, even if other
sources repeat parts of them.

| Control | Effect |
|---|---|
| Examples | Ready-made source sets to try (classic discoveries, 3-hop chains, lab experiments, conflicting evidence, a case that needs a linker); picking one fills in the sources and the hop settings. They live in `frontend/src/examples.ts` |
| + Add source / ✕ | Up to 10 sources; each needs a unique name |
| Max hops | Longest path, in relations (2 = a → b → c) |
| Click a path | Highlight it on the graph and show, for every hop, the source and sentence it came from |
| Paths / Insights | Switch the list between cross-source paths and what the graph says about the state of knowledge |
| Click an insight | Highlight it: a cluster or both sides of a bottleneck with the relations inside, a connector, a relation |
| Colour nodes by cluster | Colour entities by knowledge cluster instead of type |

Every relation carries a small disc with **how many sources state it**
(dark from 2 up; hover the relation for their names), so "fish oil reduces
blood viscosity" said by three articles shows a 3. This also works on the
Extract tab when you add texts to the current graph.

**Insights** lists knowledge clusters, **bottlenecks** (two clusters joined by
a single relation, marked "the only route" when nothing else connects them and
"one source" when a single article states it: where knowledge is thin and
worth investigating), unconnected areas, key connectors, the best-supported
relations and disputes (main README, "Insights"). The example "A bottleneck
between two fields" shows one.

Relations are coloured by the source that states them (dark when several
sources do), drawn thicker the stronger their evidence, and dashed when
sources disagree; the weaker side of a disagreement is red, and stays in the
graph. The **Sources** panel lists each source's study parameters (hover a
value for the words it came from), its score with the breakdown, and values
the profiler returned that the text doesn't back up. Path cards show the
path's strength and a ⚠ flag when it relies on a disputed relation, or on the
weaker side of one. Extract shows the same Sources panel; study details never
become nodes. Arrows in labels show qualifiers: `↑WORSENS` means a *high*
subject worsens the object (main README, "Qualifiers"). Each path shows the
effect its chain suggests, e.g. **fish oil may alleviate Raynaud's disease**
(green for alleviate, red for worsen); it is a hypothesis, not a finding.
Relations are followed both ways, so every shape of path is found: chains
(a → b → c), shared targets (a → b ← c: both act on b) and common causes
(a ← b → c: b acts on both). Path cards name the shape when it isn't a chain;
only chains get an effect, since the other shapes link their ends without one
acting on the other. Entities from different sources are matched by name, ignoring
case, punctuation and a leading "the". The GUI has no embedding linker, so
synonyms ("p53" / "TP53") stay separate; use the CLI with a linker for that
(main README, "Discovery").

## Layout

```
gui/
├── docker-compose.yml
├── backend/            FastAPI + uv. Depends on graph-extraction[anthropic] via path ../..
│   ├── app/main.py     /api/health, /api/config, /api/extract, /api/discover, /api/pipeline/*
│   ├── app/pipeline.py the pipeline editor: blocks offered, checks, server-only options
│   ├── app/ideas.json  blocks worth adding, shown in the palette
│   └── app/json_sink.py  registers sink "json"
└── frontend/           Vite + React + TypeScript + react-force-graph-2d, served by nginx
```

## API

`GET /api/config` returns the configured model choices and their supported
efforts. `POST /api/extract`, body
`{"text": "...", "pipeline": {...}}` or `{"text": "...", "model": "claude-haiku-5-5", "effort": "low" | null}`,
returns the raw `Extraction` and the graph as `{nodes, links}`. A `pipeline`
is a config as in the YAML files (`chunker`, `extractor`, `linker`,
`ontologies`); without one, `model` (a catalogue entry ID, default
`default_model`) runs a paragraphs → LLM pipeline. Options the server owns
(`base_url`, `cache_dir`, client objects) and other sections (`sink`) are
rejected with 400.

`GET /api/pipeline/catalog` returns the stages, every block with its options
(kind, default, description, nested stage) and whether it is available, the
ideas, the default pipeline and the models. `POST /api/pipeline/check`, body
`{"pipeline": {...}}`, returns `{"errors": [{"path", "message"}], "yaml": "..."}`
without building anything.

`POST /api/discover`, body `{"sources": [{"name": "A", "text": "..."}, ...],
"pipeline": {...}, "max_hops": 2, "undirected": true}` (2–10
sources, `max_hops` 2–4), returns the merged graph (`{nodes, links}`, each
with its `sources`), the source names, and the cross-source `paths`, each with
its hops and their evidence sentences.
