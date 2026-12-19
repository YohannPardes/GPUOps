# The control plane: API and tick in one process. Node agents run natively on the GPU machines.
FROM python:3.12-slim

RUN pip install --no-cache-dir "uv>=0.9"
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH
WORKDIR /app

# DOCLING=1 adds PDF and DOCX ingest (several GB, with torch); set knowledge.docling in config.yaml to use it
ARG DOCLING=0
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev $([ "$DOCLING" = 1 ] && echo --group docling)

COPY gpuops gpuops
COPY gpuops_job gpuops_job
COPY config.yaml fleet.yaml ./

EXPOSE 8000
CMD ["python", "-m", "gpuops.main", "--config", "config.yaml"]
