# syntax=docker/dockerfile:1
# Training job: raw plates in, an ONNX model out. CPU-only PyTorch.
# Build from the repository root:
#   docker build -f docker/train.Dockerfile -t hte-lab-train:0.9.0 .
# Run with a working folder that holds params.yaml and data/plates:
#   docker run --rm -v <folder>:/work hte-lab-train:0.9.0

ARG PYTHON_VERSION=3.13
ARG UV_VERSION=0.13

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
COPY pyproject.toml uv.lock .python-version README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group train --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group train --no-editable

FROM python:${PYTHON_VERSION}-slim
RUN groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 --create-home app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    HTE_LAB_TRACKING=off
USER app
# The job reads params.yaml and data/plates from /work and writes
# data/prepared, models and metrics back there; the image keeps nothing.
WORKDIR /work
VOLUME ["/work"]
CMD ["python", "-m", "hte_lab.pipeline.build_model"]
