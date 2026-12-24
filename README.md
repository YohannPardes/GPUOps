# GPUOps AI

An AI operations assistant for a small multi-GPU fleet: local GPU machines plus cloud GPUs rented on demand. It
watches the fleet's telemetry, investigates incidents with a LangChain agent grounded in runbooks and past incidents,
schedules GPU jobs with deterministic admission control and preemption, and talks to the administrator over
Telegram, where risky actions wait for an Approve or Reject press.

The rule throughout: **the agent recommends, the deterministic backend validates and executes.**

![Architecture](docs/architecture.png)

## What it does

- **Monitors** every GPU (NVML locally, SSH on Linux servers, replayed telemetry for tests) against monitoring rules,
  including rules written in plain language ("alert me when any GPU is above 85 C for 2 minutes").
- **Investigates** anomalies and failed jobs with a LangChain tool-calling agent, grounded in a RAG knowledge base of
  runbooks, GPU documentation and past incidents, and files a Pydantic `IncidentReport`. It says when the evidence is
  insufficient instead of guessing.
- **Answers questions** about the fleet from Telegram or the API.
- **Schedules jobs** on the GPU that fits, by importance, stops lower checkpointable jobs to make room, and bursts to
  a cloud GPU when nothing local fits, only after a person approves the spend.
- **Learns from corrections:** when a person corrects a diagnosis, the agent writes itself a note that later
  investigations can retrieve.
- **Uses several LLMs at once:** Claude, any OpenAI-compatible API and Ollama, each the fallback of the one before.

## The parts

Each part has its own README with how to set it up and run it.

| Part | Where | README |
|---|---|---|
| Control plane: API, tick, agent, scheduler, Telegram bot | `gpuops/` | [gpuops/README.md](gpuops/README.md) |
| Node agent and the job checkpoint helper, on each GPU machine | `gpuops/node_agent/`, `gpuops_job/` | [gpuops/node_agent/README.md](gpuops/node_agent/README.md) |
| Knowledge base documents: runbooks, policies, GPU documentation | `docs/runbooks/`, `docs/knowledge/` | [docs/README.md](docs/README.md) |
| Evaluation: rules vs LLM vs RAG vs agent, on 32 fault-injection scenarios | `evaluation/` | [evaluation/README.md](evaluation/README.md) |
| Live demo: two simulated machines beside a real one, and jobs that break | `demo/` | [demo/README.md](demo/README.md) |
| Tests and development workflow | `tests/` | [tests/README.md](tests/README.md) |

## Results

On 32 fault-injection scenarios (16 dev, 16 held out), rules alone score 69% on the held-out set. They never raise a
false alarm, but they miss VRAM leaks and jobs that fail on their own bugs. With Claude Opus 5.5, one LLM call scores
98%, retrieval 94% and the agent 92%, and the agent also files actions for most incidents. The per-scenario results for
qwen3:8b, Sonnet 5.5 and Opus 5.5, and the failure modes of each, are in
[evaluation/README.md](evaluation/README.md#results).

[Documentation.md](Documentation.md) explains the architecture, the components, the agent's tools, the integrations,
the decisions and the challenges. [docs/modules/](docs/modules/) has one reference page per module.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Docker with Compose, and at least one LLM (a Claude API key,
any OpenAI-compatible API, or [Ollama](https://ollama.com) on a GPU machine). Embeddings default to Ollama's
`nomic-embed-text`.

```sh
git clone https://github.com/yohannpardes/gpuops.git
cd gpuops
uv sync
cp .env.example .env                 # fill in a collector token, one LLM, and optionally Telegram
# edit fleet.yaml: your machines
ollama pull nomic-embed-text         # the embeddings; if Ollama is on another machine, set GPUOPS_EMBEDDINGS_URL in .env

docker compose up -d --build         # control plane on port 8000, Qdrant on 127.0.0.1:6333
docker compose run --rm -v ./docs:/docs:ro gpuops python -m gpuops.ingest /docs/runbooks /docs/knowledge

# on each GPU machine
uv sync --group node
GPUOPS_COLLECTOR_TOKEN=... uv run python -m gpuops.node_agent.main --node workstation --control-plane http://<server>:8000
```

Then open `http://<server>:8000/docs`, or write to your Telegram bot. The details of each step are in the part's
README.
