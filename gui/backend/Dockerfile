# Build context is the repository root, so the image can install the
# graph-extraction package from ../.. exactly as the backend's pyproject says.
FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /bin/uv

ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /repo

# The package (installed as a dependency, untouched).
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# The backend addon.
COPY gui/backend/pyproject.toml gui/backend/uv.lock ./gui/backend/
# Optional pipeline blocks, installed by default (PyTorch CPU, ~1 GB); EXTRAS="" leaves them out.
ARG EXTRAS="embeddings ontologies gliner"
RUN uv sync --project gui/backend --frozen --no-dev $(for e in $EXTRAS; do printf -- '--extra %s ' "$e"; done)
COPY gui/backend/app ./gui/backend/app

WORKDIR /repo/gui/backend
EXPOSE 8000
CMD ["/opt/venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
