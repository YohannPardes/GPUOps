# GPUOps AI

An agentic manager for a multi-GPU fleet of local and cloud nodes: monitoring, incident investigation,
scheduling and Telegram. Work in progress.

## Run it

Three files configure it: `fleet.yaml` (the hardware), `config.yaml` (budgets, scheduling, knowledge base, server)
and `.env` (secrets: copy `.env.example`).

**Control plane and Qdrant**, on the server:

```sh
cp .env.example .env            # fill it in
docker compose up -d --build    # API on port 8000; the tick runs every server.tick_interval_s
```

Without Docker: `uv run --env-file .env python -m gpuops.main --config config.yaml` (Qdrant must be running at
`knowledge.qdrant_url`).

**Node agent**, on each GPU machine listed in `fleet.yaml`:

```sh
uv sync --group node            # NVML and psutil
GPUOPS_COLLECTOR_TOKEN=... uv run python -m gpuops.node_agent.main --node workstation --control-plane http://<server>:8000
```

Ctrl+C (or `docker compose stop`) stops the API, then lets the current tick finish before exiting.
