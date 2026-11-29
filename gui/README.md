# Graph Extraction GUI

An optional web UI for `graph-extraction`. Write text, press **▶ Extract**, and explore the resulting knowledge graph.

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

## Available models

The GUI's model menu is configured in `backend/app/models.json`. Each entry has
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

## Layout

```
gui/
├── docker-compose.yml
├── backend/            FastAPI + uv. Depends on graph-extraction[anthropic] via path ../..
│   ├── app/main.py     /api/health, /api/config, /api/extract
│   └── app/json_sink.py  registers sink "json"
└── frontend/           Vite + React + TypeScript + react-force-graph-2d, served by nginx
```

## API

`GET /api/config` returns the configured model choices and their supported
efforts. `POST /api/extract`, body
`{"text": "...", "model": "claude-haiku-5-5", "effort": "low" | null}`,
returns the raw `Extraction` and the graph as `{nodes, links}`. `model` is a
catalogue entry ID and may be omitted to use `default_model`.
