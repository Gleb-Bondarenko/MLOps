# syntax=docker/dockerfile:1
# Prediction service: FastAPI + ONNX Runtime, without PyTorch or MLflow.
# Build from the repository root:
#   docker build -f docker/serve.Dockerfile -t hte-lab-serve:0.9.0 .

ARG PYTHON_VERSION=3.13
ARG UV_VERSION=0.13

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --- Stage 1: install the service's dependencies into a virtual environment.
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group serve --no-install-project

# Then the project itself, installed as a regular package, not a link to /build.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group serve --no-editable

# --- Stage 2: the runtime image gets the environment and nothing else.
FROM python:${PYTHON_VERSION}-slim
RUN groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 --create-home app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    HTE_LAB_MODEL_PATH=/models/mlp.onnx
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.source="https://github.com/Gleb-Bondarenko/MLOps"
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "hte_lab.service:app", "--host", "0.0.0.0", "--port", "8000"]
