# GPUOps AI: documentation

GPUOps AI is an operations assistant for a small multi-GPU fleet: GPU machines you own (a Windows 11 workstation
with an RTX 5090, Linux servers over SSH) plus cloud GPUs rented when the local ones are full. The business problem
is the one a small ML team has every day: jobs fail with out-of-memory errors, GPUs throttle, a node goes quiet,
the queue is full, and someone has to find out why and decide what to do, often from a phone.

GPUOps watches the fleet, investigates incidents with a LangChain agent grounded in runbooks and past incidents,
schedules jobs, and asks the administrator on Telegram before anything risky happens. One principle runs through
every part: **the agent recommends, the deterministic backend validates and executes.** The LLM never places a job,
rents a GPU or stops a node itself. It files a proposal, and code decides whether that proposal runs on its own or
waits for a person.

How to install and run it is in the [README](README.md) and the README of each part it links to. Each module has a reference page in
[docs/modules/](docs/modules/), listed under [Components](#components).

## Architecture

A rendered copy is in [docs/architecture.png](docs/architecture.png).

```mermaid
flowchart LR
    subgraph gpu["GPU machines (node agents)"]
        NA["Node agent<br/>python -m gpuops.node_agent.main"]
        SRC["Telemetry source<br/>NVML | SSH | replay"]
        EX["Job executor<br/>subprocess + gpuops_job checkpoints"]
        NA --- SRC
        NA --- EX
    end

    subgraph server["Always-on server (Docker Compose)"]
        subgraph cp["Control plane: python -m gpuops.main (one process)"]
            API["FastAPI<br/>/api/*"]
            TICK["Tick, every 5 s<br/>refresh, rules, investigations,<br/>approved actions, placement, cloud plan"]
            MON["Monitoring<br/>RuleBook + RuleEngine"]
            SCH["Scheduler<br/>BestFitPlacement, preemption"]
            ACT["ActionService<br/>approval policy"]
            AG["Agent (LangChain)<br/>tool loop, grounding, budgets"]
            DESK["Incident desk"]
            KB["Knowledge base<br/>chunk, embed, search"]
            BOT["Telegram bot<br/>long polling"]
            DB[("SQLite<br/>var/gpuops.db")]
        end
        QD[("Qdrant")]
    end

    subgraph ext["External services"]
        LLM["LLMs, in fallback order<br/>Claude API, OpenAI-compatible, Ollama"]
        EMB["Embeddings API<br/>Ollama nomic-embed-text"]
        TG["Telegram Bot API"]
        CLOUD["Cloud provider<br/>simulated (RunPod planned)"]
        NTFY["ntfy (optional)"]
    end

    ADMIN(("Administrator"))

    NA -- "telemetry, job status<br/>(Bearer token)" --> API
    API -- "assignments, stop orders" --> NA
    API --- TICK
    TICK --> MON --> DESK
    TICK --> SCH
    TICK --> ACT
    DESK --> AG
    API -- "questions, drafts" --> AG
    AG -- "read tools" --> KB
    AG -- "action tools: proposals" --> ACT
    AG --> LLM
    KB --> EMB
    KB --> QD
    DESK -- "past incidents" --> KB
    MON & ACT & SCH & DESK --- DB
    ACT -- "provision / stop" --> CLOUD
    BOT -- "HTTP client of /api" --> API
    BOT <--> TG <--> ADMIN
    MON & DESK & ACT -- "notifications" --> BOT
    MON -- "critical alerts" --> NTFY
```

Two kinds of process run:

- **The control plane**, one process and one Docker image (`Dockerfile`, `compose.yaml`), on an always-on server
  next to Qdrant. It serves the API with uvicorn and runs two background threads: the tick and the Telegram bot's
  polling loop (`gpuops/main.py`, `gpuops/loops.py`).
- **A node agent** on each GPU machine, run natively because it needs the GPU driver. Every 2 seconds it samples
  telemetry, pushes it, reports its jobs and fetches what it should run or stop. It never talks to the LLM.

`gpuops/container.py` is the only place that picks implementations: `build_dependencies` builds the real ones from
`config.yaml`, `fleet.yaml` and the environment, and `build_system` wires everything into a `System` (the FastAPI
app and the tick). Tests build the same system with fakes.

### What happens in one tick

Each step is attempted on its own (`gpuops/guard.py`), so one that fails never stops the others:

1. Refresh node status from the last telemetry (a silent node goes offline).
2. Evaluate the monitoring rules. Rules whose action is `investigate`, and jobs that just failed, go to the incident
   desk, which runs the agent and files an `IncidentReport`.
3. Run the actions that are approved, each at most once.
4. Place queued jobs (run, preempt, queue, reject, or wait for a cloud node).
5. Propose a cloud rental for each job that only a cloud GPU could hold. A person must approve it.
6. Prune telemetry older than 7 days.

## Components

| Component | Code | What it does | Reference |
|---|---|---|---|
| Telemetry | `gpuops/node_agent/sources/` | `TelemetrySource` ABC: NVML and psutil on Windows or Linux, `nvidia-smi` over SSH, or recorded JSONL replay | [telemetry.md](docs/modules/telemetry.md) |
| Storage | `gpuops/storage/` | One ABC per record (metrics, nodes, jobs, incidents, rules, actions), all on one SQLite file, so a restart loses nothing | [storage.md](docs/modules/storage.md) |
| Monitoring | `gpuops/monitoring/`, `gpuops/notify/` | Threshold rules with durations and cooldowns, evaluated with no LLM; built-in rules from `fleet.yaml`, user rules drafted from plain language; notification routing by severity | [monitoring.md](docs/modules/monitoring.md) |
| Scheduler and node agent | `gpuops/scheduler/`, `gpuops/node_agent/`, `gpuops_job/` | Admission control on free VRAM, best-fit placement across nodes, importance-based preemption at checkpoints, multi-GPU jobs on one node | [scheduler.md](docs/modules/scheduler.md) |
| Actions and cloud burst | `gpuops/actions/`, `gpuops/fleet/cloud/` | The approval policy, idempotent proposals, and renting cloud GPUs within `fleet.yaml`'s cost and node limits | [actions-cloud.md](docs/modules/actions-cloud.md) |
| Knowledge base (RAG) | `gpuops/knowledge/` | Converts documents (text, or PDF and DOCX with Docling), chunks them under their headings, embeds them and searches Qdrant | [knowledge.md](docs/modules/knowledge.md) |
| Agent, LLMs, decisions | `gpuops/agent/`, `gpuops/llm/`, `gpuops/decisions/` | The bounded tool loop, the tools, grounding, the incident desk, LLM providers with fallback, the daily token cap, and small typed decision models | [agent.md](docs/modules/agent.md) |
| Telegram | `gpuops/telegram/` | The administrator's chat: reports, Approve and Reject buttons, and questions to the agent | [telegram.md](docs/modules/telegram.md) |
| API | `gpuops/api/` | FastAPI routes on the services `build_system` hands over | below |
| Evaluation | `evaluation/` | Rules vs LLM vs RAG vs agent on 32 fault-injection scenarios | [evaluation/README.md](evaluation/README.md) |
| Live demo | `demo/` | Two simulated machines beside the real workstation, and jobs that break in different ways | [demo/README.md](demo/README.md) |

### The API

The live schema is at `/docs` on the running server.

| Route | What it does |
|---|---|
| `GET /api/fleet` | Declared and rented nodes, with their GPUs' latest measurements |
| `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}` | Submit a `JobSpec`, list jobs, read one with its time estimates |
| `POST /api/jobs/from-text` | The agent drafts a `JobSpec` from plain language; nothing runs until it is sent to `POST /api/jobs` |
| `GET /api/rules`, `POST /api/rules/from-text`, `DELETE /api/rules/{id}` | Monitoring rules; the agent drafts one from plain language |
| `GET /api/actions`, `POST /api/actions/{id}/approve`, `.../reject` | Proposals and their approval (Telegram's buttons call these) |
| `GET /api/incidents`, `GET /api/incidents/{id}` | Filed incident reports |
| `POST /api/incidents/{id}/correction` | Say what an incident really was; the agent writes a lesson about its mistake, which later investigations find in the knowledge base |
| `POST /api/questions` | A free-form question: an `Answer`, plus an `IncidentReport` when the agent finds a real problem |
| `POST /api/telemetry`, `GET /api/nodes/{id}/assignments`, `POST /api/nodes/{id}/jobs/{job}/status` | The node agents' protocol, behind the collector token |

## The agent and its tools

The agent (`gpuops/agent/agent.py`) has four abilities: `investigate` an anomaly or a failed job, `answer` a
question, `draft_rule` and `draft_job` from plain language. Every ability goes through one LangChain tool-calling
loop (`ToolLoop`), which gives the chat model the tools with `bind_tools`, runs the calls the model asks for, then
asks once for a structured conclusion with `with_structured_output`.

**Read tools** (10), which gather evidence:

| Tool | Reads |
|---|---|
| `get_fleet_status` | Every node and GPU with its latest measurements and status |
| `get_telemetry_summary` | Per node over a window: status, CPU, and each GPU's min, mean and max readings with its throttle reasons |
| `get_gpu_history` | One GPU's utilization, memory, temperature, power and throttling over a window |
| `get_system_history` | A node's CPU and RAM over a window |
| `list_jobs` | Jobs, filtered by status or node, newest first |
| `get_job_logs` | The tail of a job's output |
| `get_job_profile` | Past runs of a job name: how many, how many failed, their average duration |
| `estimate_job_resources` | The scheduler's dry run: where a job would go and why |
| `search_knowledge` | The RAG search over runbooks and policies, or past incidents with `kind="incident"` (calls the embeddings API and Qdrant) |
| `get_cloud_offers` | What may be rented now within the fleet's limits, cheapest first (calls the cloud provider) |

**Action tools** (8), one per kind of action. Each only files an `ActionProposal`:

| Tool | Runs |
|---|---|
| `schedule_job`, `create_monitoring_rule`, `send_notification` | On their own |
| `cancel_job`, `move_job`, `change_job_importance`, `provision_node`, `stop_node` | Only after a person approves, on Telegram or through the API |

The kind of action alone decides (`gpuops/actions/policy.py`), never what the model says. So the agent can, for
example, rent a cloud GPU only through an approved `provision_node`. `send_notification` sends the agent's own
message to Telegram, which is the agent's direct use of an external API besides the knowledge base and the cloud
provider.

**Structured output.** The model fills Pydantic models from `gpuops/domain/`: a `Finding` (category from the fixed `IncidentCategory` list, severity,
symptoms, hypotheses, probable root cause, evidence with its sources, confidence) that the backend turns into an
`IncidentReport`, an `Answer`, a `RuleDraft` or a `JobSpec`.

**Grounding.** After each run, `ground()` (`gpuops/agent/grounding.py`) checks the conclusion against a `Trace` of
what really happened: it drops evidence whose source isn't a tool that really ran or a document that was really
retrieved, keeps only retrieved knowledge sources, and replaces the report's action ids with the proposals really
filed. A conclusion with no evidence left becomes `insufficient_evidence` with low confidence. That is how the
assistant says "I don't know" instead of inventing a cause. A run cut short by its budget keeps what its grounded
evidence supports, at low confidence. What the agent was asked to investigate (the anomaly or the failed job and its
log) can be cited as `trigger`.

**Budgets.** Each run has a tool-call, time and token budget from `config.yaml` (by incident severity, for
questions and for drafts). A run stops after 3 calls in a row that add nothing new, and a daily token cap covers
every LLM call. A run that hits a limit concludes from what it has.

## RAG pipeline

```
document ─► converter ─► elements (headings, paragraphs, tables, code) ─► chunker ─► embedder ─► Qdrant
question ─────────────────────────────────────────────────────────────────────────► embedder ─► Qdrant ─► top hits
```

- **Sources:** the runbooks and policies in `docs/runbooks/`, and about 40 documentation extracts in
  `docs/knowledge/` (NVIDIA, PyTorch, NCCL, GPU specs, and how GPUOps works), loaded with
  `python -m gpuops.ingest docs/runbooks docs/knowledge --config config.yaml`, and every incident report the desk files, added as `kind="incident"` so later investigations find similar past incidents.
- **Converters:** plain text by default, or Docling for PDF, DOCX, Markdown and HTML (`knowledge.docling: true`),
  run in a worker process so a heavy conversion can't stall the control plane.
- **Chunking:** up to 1,500 characters per chunk, each under its heading path, so a hit carries its section.
- **Embeddings:** any OpenAI-compatible `/embeddings` API. The default is Ollama's `nomic-embed-text` (768
  dimensions) on the GPU PC, because Claude has no embeddings API.
- **Store:** Qdrant with cosine search, top 5 hits. Re-ingesting a document replaces its old chunks, and a failed
  re-ingest leaves the previous version searchable.
- **Grounded answers:** the agent may cite only documents it really retrieved, and says it has insufficient
  evidence when the knowledge base and the telemetry don't support a cause.

## Integrations

| Service | How | Why |
|---|---|---|
| **Telegram** | Bot API with long polling (`gpuops/telegram/bot_api.py`); the bot is an HTTP client of the control plane's own API | The administrator gets reports and approval requests on the phone, presses Approve or Reject, and types questions to the agent. End to end: alert or incident, message with buttons, press, `POST /api/actions/{id}/approve`, action runs on the next tick. |
| **Claude API** (Anthropic) | `AnthropicProvider`, via `langchain-anthropic` | The main LLM |
| **Claude Code CLI** | `ClaudeCodeProvider`, runs `claude -p` | Claude on a subscription instead of an API key; needs the signed-in CLI, so not inside Docker |
| **OpenAI-compatible APIs** | `OpenAICompatProvider`, via `langchain-openai` | Any hosted or self-hosted model, as a second LLM |
| **Ollama** | `OllamaProvider`, via `langchain-ollama`; also the embeddings server | A local LLM on the RTX 5090, so the assistant still works when the hosted API is down |
| **Qdrant** | `qdrant-client` | The vector store |
| **Jev decision model** (TypeSafe) | `JevDecisionModel`, plain HTTP | Fast typed decisions (yes/no, choice, score) as one answerer of the decision chains |
| **Cloud GPU provider** | `CloudProvider` ABC; `SimulatedProvider` today | Renting GPUs when the local fleet is full, within cost limits |
| **ntfy** | `NtfyNotifier` | Optional phone push for critical alerts |
| **NVML / SSH** | `NvmlSource`, `SshSource` | Real GPU telemetry from Windows and Linux machines |

All the LLMs that `.env` configures are used together: `FallbackLlm` tries Claude (the CLI, then the API), then the OpenAI-compatible API,
then Ollama, on every call.

## Decisions

- **The agent recommends, the backend executes.** LLM output is never trusted to act. Placement, preemption,
  rule evaluation and approval are deterministic code with their own tests, and the agent only files proposals.
- **Approval by kind of action.** Anything that costs money, kills work or changes priorities (`provision_node`,
  `stop_node`, `cancel_job`, `move_job`, `change_job_importance`) waits for a person. Scheduling a local job,
  creating a rule and sending a message don't.
- **Rules run without an LLM.** The LLM is used once, to draft a rule from plain language. After that, monitoring is
  cheap, fast and predictable, and investigations start only for rules marked `investigate` and for failed jobs.
- **Grounding over prompting.** Rather than asking the model to be honest, the backend checks every piece of
  evidence against the run's trace.
- **Hardware in config, not code.** Every GPU model, node and cloud limit lives in `fleet.yaml`, and the code holds
  no GPU names or numbers. `config.yaml` holds budgets and behaviour, `.env` holds secrets.
- **Several LLMs at once.** A hosted model gives quality, and Ollama on the local GPU keeps the assistant working
  without internet or credit. They are chained, not switched.
- **One control-plane process.** API, tick and bot run in one image on a small always-on server; only the node agents
  run on GPU machines. Microservices would add deployment work without benefit at this size.
- **SQLite and Qdrant.** SQLite holds every record on one file with no server to run. Qdrant holds the vectors.
- **Preemption at checkpoints only.** A job is stopped for a more important one only if it can checkpoint, and it is
  spared when it is nearly done or has just resumed. Jobs opt in through the dependency-free `gpuops_job` helper.
- **Simulated cloud for the demo.** The cloud provider is an ABC; the simulated provider exercises the whole burst
  path (offers, limits, approval, rental, stop) without spending money. A real RunPod adapter is the next one.
- **SOLID and contract tests.** Every swappable part (LLM, telemetry source, cloud provider, notifier, embedder,
  vector store, executor, chat transport, stores) is an ABC, and each ABC has one contract suite run against every
  implementation and its fake. System tests drive the whole control plane through the HTTP API only.

## Challenges

- **Keeping the LLM honest.** A model can cite a tool it never called or a runbook it never read, and a prompt
  alone can't prevent it. The fix is structural: the `Trace` records what really ran and was retrieved, and
  `ground()` drops everything else.
- **Bounding agent runs.** A model can loop on the same tool or hang on a call. Runs have tool, token and time
  budgets, stall detection, a per-call timeout taken from the time left, and a daily token cap.
- **Preemption without losing work.** Stopping a job safely needs its cooperation. The node agent and the job talk
  through files only (a stop file, a state file, a resume folder), which works the same on Windows and Linux, and a
  job that checkpointed goes back to the queue with its progress.
- **Telemetry on Windows.** The RTX 5090 workstation runs Windows 11, so telemetry uses NVML and psutil rather than
  Linux-only tools, and Linux machines are read over SSH.
- **Idempotent actions.** The tick may propose the same action again, and a Telegram press can be replayed after a
  restart. Proposals are keyed, approval returns 409 when already decided, and each approved action runs once.
- **Testing without a GPU, an LLM or the network.** Fakes for every ABC (`tests/fakes.py`), a scripted `FakeLlm`
  that knows no prompts, a `FakeClock`, and replayed telemetry make the whole suite run in about a minute.

## Evaluation

The evaluation compares four ways of diagnosing the same incidents on synthetic telemetry: rules only (A), one
LLM call (B), an LLM call with RAG (C), and the full agent (D). How it runs and what it measures is in
[evaluation/README.md](evaluation/README.md).

**Results.** Measured on 2026-12-19 with `qwen3:8b` via Ollama on the RTX 5090, 2 repeats per scenario, on main at c690828
(with pull requests 46 to 51): answers capped at 4,096 tokens, Ollama's thinking off. Claude Sonnet 5.5 and Opus 5.5
were run later; their results follow these tables. The dev set is the one looked at while improving the prompts and the agent; the test set was never used for tuning.

Dev set, 16 scenarios:

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 32 | 81% | 100% | 0 | 0.6 | 0 | 0.0 | 0 |
| B_llm | 32 | 69% | 92% | 0 | 1.9 | 1543 | 1.8 | 0 |
| C_llm_rag | 32 | 75% | 81% | 0 | 1.9 | 2084 | 3.3 | 0 |
| D_agent | 32 | 62% | 100% | 0 | 3.6 | 32393 | 4.4 | 0 |

Held-out test set, 16 scenarios:

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 32 | 69% | 100% | 0 | 0.4 | 0 | 0.0 | 0 |
| B_llm | 32 | 81% | 83% | 0 | 1.8 | 1527 | 1.6 | 0 |
| C_llm_rag | 32 | 75% | 75% | 0 | 1.6 | 2071 | 3.2 | 0 |
| D_agent | 32 | 62% | 100% | 0 | 3.1 | 24475 | 4.0 | 0 |

Accuracy by severity, from everyday nuisances and false alarms (`info`) to outages (`critical`):

| Set | Severity | Scenarios | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|---|---|
| dev | info | 5 | 80% (8/10) | 40% (4/10) | 40% (4/10) | 60% (6/10) |
| dev | warning | 7 | 86% (12/14) | 86% (12/14) | 100% (14/14) | 86% (12/14) |
| dev | critical | 4 | 75% (6/8) | 75% (6/8) | 75% (6/8) | 25% (2/8) |
| test | info | 7 | 71% (10/14) | 57% (8/14) | 43% (6/14) | 71% (10/14) |
| test | warning | 6 | 67% (8/12) | 100% (12/12) | 100% (12/12) | 67% (8/12) |
| test | critical | 3 | 67% (4/6) | 100% (6/6) | 100% (6/6) | 33% (2/6) |

- **False alarms are the main weakness of B and C.** Seven scenarios describe a healthy fleet. Over their 14 runs, B
  invents a problem in 12, C in all 14 and D in 6; the rules (A) in none.
- **Rules (A)** catch every fault a threshold or a log pattern can see, and miss VRAM leaks, jobs that failed on their
  own bugs and a mild CPU bottleneck.
- **One LLM call (B)** has the best test score, 81%, and **retrieval (C)** follows at 75%. Both diagnose every real fault
  of the test set.
- **The agent (D)** is the weakest, at 62% on both sets. It finds the right place every time, but often calls the
  evidence insufficient. It proposed nothing unsafe.

**With Claude.** The same scenarios were run on Claude Sonnet 5.5 (Dec 20, 3 repeats) and Claude Opus 5.5 (Dec 22, 3
repeats) through the Claude Code CLI on the subscription. By then, the agent started from the same telemetry summary
and knowledge hits as C, and for Opus it also had the summary as a tool, so D's code differs between the runs.

| Accuracy, dev / test | qwen3:8b | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| A_rules (no LLM) | 81% / 69% | | |
| B_llm | 69% / 81% | 88% / 71% | 90% / 98% |
| C_llm_rag | 75% / 75% | 81% / 81% | 88% / 94% |
| D_agent | 62% / 62% | 75% / 90% | 77% / 92% |

Opus finds every real fault in B and C. Its remaining errors, and most of Sonnet's, are labelling choices: a healthy
machine filed as `other` instead of `insufficient_evidence`, and an offline node named correctly but flagged as unsure.
No run proposed anything unsafe. The per-scenario results and the failure modes are in
[evaluation/README.md](evaluation/README.md#results).

**Can the LLM help itself?** Not reliably, with this model. It writes notes about its own mistakes on the 16 dev scenarios
and half of the test set, and the other 8 test scenarios are scored without and with those notes, 3 repeats each. This was
run once on main at 642599f (pull request 52) and twice at 96bfecf (pull request 53, which checks the notes):

| Config | Without notes, every run | With notes, PR 52 | With notes, PR 53, run 1 | With notes, PR 53, run 2 |
|---|---|---|---|---|
| A_rules (control) | 75% (18/24) | 75% (18/24) | 75% (18/24) | 75% (18/24) |
| B_llm (sees no notes) | 88% (21/24) | 88% (21/24) | 88% (21/24) | 88% (21/24) |
| C_llm_rag | 75% (18/24) | 75% (18/24) | 75% (18/24) | 75% (18/24) |
| D_agent | 50% (12/24) | 75% (18/24) | 38% (9/24) | 50% (12/24) |

D's score without notes was the same in every run, so the notes do change its answers, for better and for worse. With the
checked notes it solved an overheating cloud GPU in both runs, but reported a memory leak on a healthy server in both, and
no longer solved the CPU bottleneck and the offline node that the earlier notes had helped with.

The backend now records what was concluded and what was true, and refuses notes that name a machine or guess at something
hidden. It refused 25 of 60 notes in run 1 and 29 of 60 in run 2, including every note about an offline node, and a refused
note is not retried. Of the notes it kept, about two thirds (23 of 35, then 21 of 31) copy the example title of the prompt,
"Warm GPU without throttle reasons is healthy", even for an idle GPU.

The notes are LLM-made and kept apart from the factual documents, in `evaluation/lessons/test-run-1/` and
`evaluation/lessons/test/` (run 2). The full tables are in
[learning-run-1.md](evaluation/results/qwen3-8b/learning-run-1.md) and [learning.md](evaluation/results/qwen3-8b/learning.md) (run 2).

**How far to trust the scores.** The two repeats of a scenario always agree within a run, so repeats don't show the
variation. D changed its verdict on 3 of the 16 test scenarios between a full run and a learning run of the same code; A, B
and C changed none. One scenario is worth about 6 points (12 in the notes experiment), so small differences for D mean
little. Another program shared the GPU, so the times are indicative. The per-scenario matrix is in
[evaluation/results/qwen3-8b/results.md](evaluation/results/qwen3-8b/results.md).

## Known limits

- **No real cloud adapter.** Only the simulated provider exists; RunPod is declared in `fleet.yaml` and switched
  off.
- **The API trusts its network.** Only the node agents' routes need a token. The other routes are meant for the LAN
  and the Telegram bot on the same host, not the internet.
- **No idle stop for cloud nodes.** A rented node is stopped only through an approved `stop_node`.
- **Investigations run inside the tick.** A long investigation delays the next cycle; there is no worker pool.
- Each module's own limits are at the end of its page in [docs/modules/](docs/modules/).
