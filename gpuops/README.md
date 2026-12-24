# Control plane

The control plane is one Python process: a FastAPI server, a background tick and the Telegram bot. It runs on an
always-on machine, which doesn't need a GPU, next to Qdrant. How it is built is in
[Documentation.md](../Documentation.md#architecture).

## What you need

- Python 3.12 and [uv](https://docs.astral.sh/uv/) (`pip install uv` works), or Docker with Compose.
- At least one LLM: a Claude API key, any OpenAI-compatible API, or [Ollama](https://ollama.com) on a GPU machine.
  Every one you configure is used, in that order, so the next answers when one is down.
- An embeddings endpoint for the knowledge base. The default is Ollama with `nomic-embed-text`
  (`ollama pull nomic-embed-text`), since Claude has no embeddings API.
- Optional: a Telegram bot token from @BotFather.

## Configure

Three files, each with one job:

| File | Holds | Notes |
|---|---|---|
| `fleet.yaml` | The hardware: GPU model catalog, your nodes and their GPUs, cloud limits and providers | No GPU name or number lives in the code: all of them come from here. Each node reads telemetry through `nvml`, `ssh` or `replay`. |
| `config.yaml` | How the control plane runs: server port and tick interval, agent budgets, scheduling, decision routes, knowledge base | Paths are relative to the file. `knowledge.embeddings_url` and `knowledge.qdrant_url` default to this machine. Docker Compose replaces both (see `GPUOPS_EMBEDDINGS_URL` below). |
| `.env` | Secrets, copied from `.env.example` | Never committed. |

The variables in `.env`:

| Variable | Needed | What it is |
|---|---|---|
| `GPUOPS_COLLECTOR_TOKEN` | yes | Any long random string. Node agents send it as a Bearer token. |
| `CLAUDE_CODE_MODEL`, `CLAUDE_CODE_COMMAND` | one LLM at least | Claude on the Claude subscription, through the signed-in Claude Code CLI (`claude -p`), tried first. No API key. |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | one LLM at least | Claude. The model defaults to `claude-opus-5-5`. |
| `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | | Any OpenAI-compatible chat API. |
| `OLLAMA_URL`, `OLLAMA_MODEL` | | Ollama, for example `http://<gpu-pc>:11434` and `qwen3:8b`. With Compose, Ollama on the same machine is `http://host.docker.internal:11434`. |
| `GPUOPS_EMBEDDINGS_URL` | with Compose, if Ollama is on another machine | The embeddings API as the container reaches it, such as `http://<gpu-pc>:11434/v1`. Defaults to Ollama on the machine that runs Compose. |
| `EMBEDDINGS_API_KEY` | if your embeddings API needs one | Not needed for Ollama. |
| `JEV_DECISION_MODEL_KEY` | no | The Jev decision model (TypeSafe), first answerer of the `fast` decision chain (triage and dedup of investigations). |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ADMIN_CHAT_ID` | no | Turn the Telegram bot on. The chat id must be your private chat with the bot ([setup](../docs/modules/telegram.md#setup)). |
| `NTFY_TOPIC_URL`, `NTFY_TOKEN` | no | Phone push for critical alerts through [ntfy](https://ntfy.sh). |

## Run

**Control plane and Qdrant with Docker Compose**, on the always-on server:

```sh
docker compose up -d --build     # API on port 8000, Qdrant on 127.0.0.1:6333
docker compose logs -f gpuops
```

It works the same on Linux and on Docker Desktop (Windows, macOS). On Linux, Ollama must listen on more than localhost for
the container to reach it: start it with `OLLAMA_HOST=0.0.0.0`.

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

Before the first investigation, load the knowledge base: see [docs/README.md](../docs/README.md). Then start a
[node agent](node_agent/README.md) on each GPU machine.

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
curl -X POST http://localhost:8000/api/incidents/<id>/correction -H 'Content-Type: application/json' \
     -d '{"category": "memory_leak", "note": "VRAM grew by 1 GB an hour"}'  # the agent writes itself a lesson
```

On Telegram, type a question to the bot, and press Approve or Reject under an approval request. The demo
deployment's bot is `@GPUOpsBot`; it only answers the chat in `TELEGRAM_ADMIN_CHAT_ID`, so run your own with your
own token.
