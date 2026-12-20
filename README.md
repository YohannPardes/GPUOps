# GPUOps AI

An AI operations assistant for a small multi-GPU fleet: local GPU machines plus cloud GPUs rented on demand. It
watches the fleet's telemetry, investigates incidents with a LangChain agent grounded in runbooks and past incidents,
schedules GPU jobs with deterministic admission control and preemption, and talks to the administrator over
Telegram, where risky actions wait for an Approve or Reject press.

The rule throughout: **the agent recommends, the deterministic backend validates and executes.**

- [Documentation.md](Documentation.md): components, tools, integrations, decisions and challenges, with the
  architecture diagram.
- [docs/modules/](docs/modules/): one reference page per module.
- [evaluation/](evaluation/README.md): rules vs LLM vs RAG vs agent, on 13 fault-injection scenarios.

## What you need

- Python 3.12 and [uv](https://docs.astral.sh/uv/) (`pip install uv` works).
- Docker with Compose, on the machine that hosts the control plane.
- At least one LLM: a Claude API key, any OpenAI-compatible API, or [Ollama](https://ollama.com) on a GPU machine.
  Every one you configure is used, in that order, so the next answers when one is down.
- An embeddings endpoint for the knowledge base. The default is Ollama with `nomic-embed-text`
  (`ollama pull nomic-embed-text`), since Claude has no embeddings API.
- Optional: a Telegram bot token from @BotFather, and an NVIDIA GPU with its driver for the node agent.

## Install

```sh
git clone https://github.com/yohannpardes/gpuops.git
cd gpuops
uv sync                    # the control plane and the dev tools
cp .env.example .env       # then fill it in (see below)
```

## Configure

Three files, each with one job:

| File | Holds | Notes |
|---|---|---|
| `fleet.yaml` | The hardware: GPU model catalog, your nodes and their GPUs, cloud limits and providers | No GPU name or number lives in the code: all of them come from here. Each node reads telemetry through `nvml`, `ssh` or `replay`. |
| `config.yaml` | How the control plane runs: server port and tick interval, agent budgets, scheduling, decision routes, knowledge base | Paths are relative to the file. Set `knowledge.embeddings_url` to your embeddings server and `knowledge.qdrant_url` to Qdrant. |
| `.env` | Secrets, copied from `.env.example` | Never committed. |

The variables in `.env`:

| Variable | Needed | What it is |
|---|---|---|
| `GPUOPS_COLLECTOR_TOKEN` | yes | Any long random string. Node agents send it as a Bearer token. |
| `CLAUDE_CODE_MODEL`, `CLAUDE_CODE_COMMAND` | one LLM at least | Claude on the Claude subscription, through the signed-in Claude Code CLI (`claude -p`), tried first. No API key. |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | one LLM at least | Claude. The model defaults to `claude-opus-5-5`. |
| `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | | Any OpenAI-compatible chat API. |
| `OLLAMA_URL`, `OLLAMA_MODEL` | | Ollama, for example `http://<gpu-pc>:11434` and `qwen3:8b`. |
| `EMBEDDINGS_API_KEY` | if your embeddings API needs one | Not needed for Ollama. |
| `JEV_DECISION_MODEL_KEY` | no | The Jev decision model (TypeSafe), first answerer of the `fast` decision chain (triage and dedup of investigations). |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ADMIN_CHAT_ID` | no | Turn the Telegram bot on. The chat id must be your private chat with the bot ([setup](docs/modules/telegram.md#setup)). |
| `NTFY_TOPIC_URL`, `NTFY_TOKEN` | no | Phone push for critical alerts through [ntfy](https://ntfy.sh). |

## Run

**Control plane and Qdrant with Docker Compose**, on the always-on server:

```sh
docker compose up -d --build     # API on port 8000, Qdrant on 127.0.0.1:6333
docker compose logs -f gpuops
```

`config.yaml` and `fleet.yaml` are mounted into the container, so editing them only needs
`docker compose restart gpuops`. The SQLite database is kept in `./var`. Build with `--build-arg DOCLING=1` and set
`knowledge.docling: true` to read PDF and DOCX documents (several GB, with torch).

**Control plane without Docker** (Qdrant must already run at `knowledge.qdrant_url`):

```sh
uv run --env-file .env python -m gpuops.main --config config.yaml
```

One process serves the API with uvicorn and runs, on background threads, the tick every `server.tick_interval_s`
seconds (rules, investigations, approved actions, placement, cloud planning, telemetry pruning) and the Telegram
bot. Ctrl+C or `docker compose stop` stops the API, then lets the current tick finish.

**Load the runbooks and the GPU documentation into the knowledge base**, once and whenever they change:

```sh
uv run --env-file .env python -m gpuops.ingest docs/runbooks docs/knowledge --config config.yaml
```

With Compose: `docker compose run --rm -v ./docs:/docs:ro gpuops python -m gpuops.ingest /docs/runbooks /docs/knowledge`.
It reads `.md` and `.txt` as text, and `.pdf` and `.docx` when `knowledge.docling` is true. Files named `policy-*`
become policies, `profile-*` profiles, and the rest runbooks (`--kind`), unless a file's YAML front matter sets its
`kind`, `title`, `source` and `url`, as every file in `docs/knowledge/` does. Re-running replaces each document. Run it once
before the first investigation; incident reports are added to the knowledge base on their own as they are filed.

**Node agent**, on each GPU machine listed in `fleet.yaml`, natively (it needs the GPU driver):

```sh
uv sync --group node             # NVML and psutil
GPUOPS_COLLECTOR_TOKEN=... uv run python -m gpuops.node_agent.main --node workstation --control-plane http://<server>:8000
```

On Windows PowerShell, set the token first with `$env:GPUOPS_COLLECTOR_TOKEN="..."`. `--node` is the node's `id` in
`fleet.yaml`. The agent samples telemetry every 2 seconds (`--interval`), runs the jobs placed on its node, and keeps
each job's logs and checkpoints under `var/jobs` (`--work-dir`). Jobs that should be preemptible call
`gpuops_job.checkpoint(...)` (see [the scheduler doc](docs/modules/scheduler.md)).

## Use it

The API is documented live at `http://<server>:8000/docs`. A few calls:

```sh
curl http://localhost:8000/api/fleet                                  # nodes, GPUs, latest measurements
curl -X POST http://localhost:8000/api/questions -H 'Content-Type: application/json' \
     -d '{"question": "Why is the workstation GPU slow?"}'           # an Answer, plus an incident when there is a real problem
curl -X POST http://localhost:8000/api/rules/from-text -H 'Content-Type: application/json' \
     -d '{"text": "alert me when any GPU is above 85 C for 2 minutes"}'
curl -X POST http://localhost:8000/api/jobs -H 'Content-Type: application/json' \
     -d '{"name": "finetune", "command": ["python", "train.py"], "estimated_vram_gb": 20, "checkpointable": true}'
curl http://localhost:8000/api/actions?status=pending                 # what waits for approval
curl -X POST http://localhost:8000/api/actions/<id>/approve
```

On Telegram, type a question to the bot, and press Approve or Reject under an approval request. The demo
deployment's bot is `@GPUOpsBot`; it only answers the chat in `TELEGRAM_ADMIN_CHAT_ID`, so run your own with your
own token.

## Evaluate

```sh
uv run python -m evaluation --configs A                    # rules only, no LLM needed
uv run --env-file .env python -m evaluation --configs A B C D --repeats 2
```

B, C and D use the LLMs in `.env`. C and D also need `EMBEDDINGS_URL`, `EMBEDDINGS_MODEL` and
`EMBEDDINGS_DIMENSION` (for Ollama: `http://<gpu-pc>:11434/v1`, `nomic-embed-text`, `768`). The results land in
[evaluation/results/results.md](evaluation/results/results.md).

## Develop

```sh
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
uv run pytest -m integration      # opt-in: real LLMs, Telegram, Jev (needs their variables)
```

Every change is test-driven, and the tests are contract tests at two levels: module tests in `tests/modules/` and
system tests through the HTTP API in `tests/e2e/`. See [CLAUDE.md](CLAUDE.md) for the rules.
