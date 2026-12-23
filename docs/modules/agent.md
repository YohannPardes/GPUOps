# Agent, LLM providers and decision models

Three packages work together here:

- `gpuops/agent` holds the agent's abilities, its tool loop, its tools and grounding.
- `gpuops/llm` holds the chat model providers and the daily token meter.
- `gpuops/decisions` holds the small typed decisions: Jev, the LLM fallback and hard-coded rules.

The agent recommends, and the backend decides: every claim is checked against what really happened in the run, and every action is only a proposal.

## Agent (`gpuops/agent/agent.py`)

Build it with `Agent(llm, backend, limits, ledger=None)`. It uses `backend.clock` as its only clock. When `ledger` is None, the agent creates its own `TokenLedger(limits.daily_tokens)` and meters `llm` on it. When you pass a ledger, `llm` must already be metered on it.

| Method | Returns | Raises |
|---|---|---|
| `investigate(about: Anomaly \| Job)` | a grounded `IncidentReport` | `AgentUnavailable` if the provider fails |
| `answer(question, node_id=None)` | `(Answer, IncidentReport \| None)` | `AgentUnavailable` if the provider fails |
| `draft_rule(text)` | `RuleDraft` | `DraftRefused`, `AgentUnavailable` |
| `draft_job(text)` | `JobSpec` | `DraftRefused`, `AgentUnavailable` |

**Contracts**

- **Which budget applies.** An investigation runs within `limits.incident[severity]`, using the anomaly's severity. A failed job always uses the `critical` budget.
- **The backend owns ids and timestamps.** The model fills a `Finding`. The backend adds `incident_id` (`INC-` and 8 hex characters), `created_at` and `action_ids` to make an `IncidentReport`.
- **An investigation always returns a report.** If the model gives no valid conclusion, or the daily cap is already reached, the report is built from what the backend knows: node, GPU, severity and symptom. It has category `unknown`, low confidence and `insufficient_evidence`.
- **Questions only get the read tools.** An `IncidentReport` comes back only if the model found a problem that still has evidence after grounding. `Answer.related_incident_id` then points to it.
- **Where an investigation starts.** Before its first tool call, `investigate` gets a brief (`gpuops/agent/brief.py`). The brief holds a summary of the last 15 minutes of fleet telemetry, citable as `telemetry`, and the knowledge base's best hits for the trigger, lessons included. The model then checks that picture with its tools and proposes fixes. The evaluation's C config gets the same brief, in a single call.
- **Past the daily cap,** `investigate` and `answer` make no LLM call and return an insufficient-evidence result. The drafts raise `AgentUnavailable`.
- **A draft is one structured call.** It never files anything. A draft that doesn't validate raises `DraftRefused`.
- **Errors in the API.** `DraftRefused` becomes 422 and `AgentUnavailable` becomes 503 (`gpuops/api/app.py`).
- **Where it is called.** `POST /api/questions` calls `answer`, and files any report it returns through the incident desk. `POST /api/rules/from-text` calls `draft_rule` and adds the draft to the rule book, which makes the agent the only rule drafter. `POST /api/jobs/from-text` calls `draft_job`, and nothing is submitted until the user sends the draft to `POST /api/jobs`. The tick sends anomalies of `investigate` rules and newly failed jobs to the incident desk.

## Tool loop (`gpuops/agent/loop.py`)

`ToolLoop.run(messages, tools, budget, schema, trace)` works like this:

1. The model calls tools until it stops, or until one of these limits is reached:
   - `budget.max_tool_calls`
   - `budget.timeout_s` (wall clock). Each model call is also given the time left as its request timeout, so a hung call can't outlive the run.
   - `budget.max_tokens` (the run's own count)
   - `stall_after_calls` stale calls in a row
   - the daily cap
2. It then asks the model once for a `schema` conclusion.

What it does along the way:

- **Results.** It returns None if the model gives no valid conclusion. A parse error comes back from the call with `include_raw`; it is never raised.
- **Provider errors.** Any exception from the provider becomes `AgentUnavailable`.
- **A stale call** repeats a (tool, args) pair already asked in this run, or fails.
- **Tool output.** Each output is cut at `MAX_TOOL_OUTPUT_CHARS` (8,000). A tool error goes back to the model as text.
- **The trace.** `Trace` records `tools_called` (successful calls only), `docs_retrieved`, `actions_filed`, and `exhausted` (a limit cut the run short).
- **The caller's list.** It doesn't change the caller's `messages`.

`ask_structured(llm, schema, messages)` is the single structured call that the conclusions and the drafts share.

## Grounding (`gpuops/agent/grounding.py`)

`ground(conclusion, trace)` checks a conclusion against the trace:

- It keeps only the evidence whose `source` is a tool that ran, or a knowledge document that was retrieved.
- It keeps only the `knowledge_sources` that were retrieved.
- It replaces an `IncidentReport`'s `action_ids` with the proposals that were really filed.
- If the run was cut short, or no evidence is left, the conclusion becomes `insufficient_evidence` with `confidence="low"`.

It checks where each piece of evidence came from, not what the evidence says.

## Tools (`gpuops/agent/tools.py`)

`Backend` holds what the tools read and file through:

- `metrics`, `nodes` and `jobs` (the storage ABCs)
- `knowledge` (`KnowledgeBase`)
- `cloud_offers(GpuRequirement) -> list[CloudOffer]`, which is `CloudBurst.offers`: what may be rented within fleet.yaml's cloud rules, cheapest first
- `estimate(JobSpec) -> Placement`, the scheduler's dry run
- `propose(action, reason, incident_id) -> ActionProposal`, which is `ActionService.propose`
- `clock`

- **`read_tools(backend, trace)`** gives:
  - `get_fleet_status`
  - `get_telemetry_summary` (optional `node_id`, `minutes` up to 60, default 15): the same summary an investigation starts from
  - `get_gpu_history` (minutes up to 1,440, `step_s` from 10 to 3,600)
  - `get_system_history`
  - `list_jobs` (newest first, `limit` up to 50, default 20)
  - `get_job_logs` (`tail` from 1 to 500)
  - `get_job_profile`
  - `estimate_job_resources`
  - `search_knowledge` (`kind="incident"` searches past incidents, `kind="lesson"` the lessons written about past mistakes)
  - `get_cloud_offers` (cheapest first)

  Arguments out of range are refused.
- **`action_tools(backend, trace, incident_id)`** gives one tool per `ActionKind`, named after it. Each tool builds the typed `Action` for its kind (for example `provision_node(provider, offer_id, reason, job_id=None)` builds a `ProvisionNode`). A tool only calls `backend.propose`, links the proposal to the incident, and tells the model whether the proposal runs on its own or waits for approval. The policy in the actions module decides which.

## Incident desk (`gpuops/agent/desk.py`)

`IncidentDesk(investigate, store, notifier, knowledge)` files what the agent concludes.

- `investigate(about)` runs the agent's investigation and files the report. It returns None, logs the error and files nothing when the agent raises `AgentUnavailable`.
- `file(report)` saves the report in the `IncidentStore`, sends the administrator one notification with its category, node and probable cause (unless the agent already wrote about this incident with `send_notification`, so each investigation gives one message), and ingests it into the knowledge base as `kind="incident"`, so later investigations find it with `search_knowledge`. A failed notification or ingest is logged, and the report stays stored.
- `correct(incident_id, Correction)` is what a person says an incident really was (`POST /api/incidents/{id}/correction`, body `{"category": ..., "note": ...}`). The agent writes a `Lesson` about its mistake with `Agent.learn(report, correction)`: a tool-loop run with the read tools only, within the drafting budget, so it looks at the real readings first. A lesson has symptoms, what it concluded, what was actually true, the readings that tell them apart, `applies_when` (at least one checkable condition with a metric and a number), `does_not_apply_when` (look-alikes) and a rule of thumb, kept general (no node, job or id). The model writes a `LessonDraft`; the backend fills `concluded` and `actually` from the report and the correction, so the two can't be swapped. A draft is refused when its title is generic or under three words, or when it names a node of the fleet or says "hidden". The lesson is ingested as `kind="lesson"`, doc id `lesson-<incident id>`, source `gpuops-agent`, apart from the factual documents; a new correction replaces it. The report itself stays as filed. 404 for an unknown incident, 503 when the agent is unavailable, 422 when the model gives no valid lesson.

## LLM providers (`gpuops/llm`)

`LlmProvider.chat_model()` returns a LangChain `BaseChatModel` that can bind tools and give structured output. Each provider builds its model once and reuses it:

| Provider | Defaults |
|---|---|
| `AnthropicProvider(api_key, model="claude-opus-5-5")` | `timeout_s=120`, `max_retries=1`, `max_output_tokens=4096`; structured output in JSON schema mode; server-side refusal fallbacks on |
| `OpenAICompatProvider(model, api_key, base_url=None)` | `timeout_s=60`, `max_retries=1`, `max_output_tokens=4096`; any OpenAI-compatible API |
| `OllamaProvider(base_url, model)` | `timeout_s=120` (also a wall-clock limit on the streamed answer), `keep_alive="30m"`, `max_output_tokens=4096` (`num_predict`), `think=False` |
| `FallbackLlm(providers)` | tries them in order for every call (plain, with tools, structured); fails only when all fail |

`llm_from_env(env, config.llm)` in `gpuops/container.py` gives each the `llm:` caps of `config.yaml` and uses every LLM the environment configures, chained with `FallbackLlm` in this order. It raises `ValueError` when none is set:

| Variables | Provider |
|---|---|
| `CLAUDE_CODE_MODEL`, `CLAUDE_CODE_COMMAND` (optional) | Claude on the subscription, through the signed-in `claude` CLI (tried first) |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` (optional) | Claude |
| `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` (optional) | any OpenAI-compatible API |
| `OLLAMA_URL`, `OLLAMA_MODEL` | Ollama |

`TokenLedger(daily_tokens, clock)` counts tokens per UTC day of the clock, is thread-safe, and offers `spend`, `exhausted` and `remaining`. `MeteredLlm(inner, ledger)` charges the ledger with the usage of every call its chat model makes, whether plain, with tools or structured. Give every module the same metered provider and the cap covers them all. It counts tokens; it doesn't refuse calls.

## Decision models (`gpuops/decisions`)

`DecisionModel.decide(state, questions) -> dict[str, Decision]` answers several typed questions in one call. It raises `DecisionUnavailable` when it can't answer. The questions come from `gpuops/domain/decisions.py`:

| Question | Decision value |
|---|---|
| `YesNo` | a bool |
| `Choice` | an option key |
| `Score` | a level index, possibly fractional |

`fits(question, decision)` checks the value's type and range. There are four implementations:

- **`JevDecisionModel(api_key)`** posts to `https://api.typesafe.ai/v1/systemone` with model `jev-latest` and a 15 s timeout. The format follows TypeSafe's OpenAPI spec, as their `typesafe-sdk` generates it.
  - Yes/no questions go over the wire as `noul`, and the answer is yes when its probability is at least 0.5.
  - A choice's options, and a score's levels (lowest first), go over the wire as `criteria`.
  - It is unavailable on an HTTP error, a malformed answer, or answers that don't fit the questions.
  - The key comes from `JEV_DECISION_MODEL_KEY`: `answerers_from_env` adds the `jev` answerer when it is set.
- **`LlmDecisionModel(llm)`** asks the chat model for structured output. It is unavailable if the call fails, or if the answers miss a key or don't fit. An Ollama answerer is the same class given an Ollama provider.
- **`RuleDecisions()`** answers every question with its `default` at confidence 1. It is unavailable if any question has no default.
- **`FallbackDecisions(models)`** returns the first model's answers that don't raise. It is unavailable if none answers.

`DecisionRoutes`, the `decisions` section of config.yaml, lists the answerers to try for each need: `fast`, `cheap`, `quality` and `routing`.

### Who asks them

A decision below `triage.min_confidence` (config.yaml, default 0.8), or a chain that can't answer, leaves the safe default.

| Caller | Chain | Question | Effect when sure |
|---|---|---|---|
| `Triage.screen` (`gpuops/agent/triage.py`), before each investigation | `fast` | Is this a repeat of an incident on the same node in the last `dedup_window_minutes`? | not investigated, nothing filed |
| same | `fast` | Does this non-critical anomaly need investigating? | no: not investigated |
| same, failed jobs | `cheap` | Why did the job fail (its own bug, GPU memory, driver, hardware, interrupted, unknown)? | its own bug: the admin is told, no agent run |
| `Triage.check`, on each report | `quality` | Does the evidence support the probable root cause? (hard-coded yes) | no: insufficient evidence, confidence low |
| `TelegramBot.route_with`, on chat text | `routing` | A question, or a monitoring rule to create? (`/rule ...` and a trailing `?` are the hard logic) | rule: `POST /api/rules/from-text` |

`IncidentDesk` takes `screen` and `check`; `build_system` passes `Triage`'s, and gives the chat bot the routing chain.

## Configuration

`AgentLimits`, the `agent` section of config.yaml, has these fields:

| Field | Meaning |
|---|---|
| `incident` | a `Budget` for each severity |
| `question` | a `Budget` for questions |
| `drafting` | a `Budget` for drafts |
| `stall_after_calls` | how many stale calls stop a run (default 3) |
| `daily_tokens` | the daily token cap |

A `Budget` has `max_tool_calls`, `timeout_s` and `max_tokens`. `config.yaml` at the repository root holds the production values, loaded by `gpuops/config.py`. The e2e tests build their own limits in `tests/e2e/conftest.py`.

## Testing

Module tests use `FakeLlm` from `tests/fakes.py`. It knows no prompts or tool names, plays a script of tool calls, reports `tokens_per_call`, can be `down`, and shows `last_prompt`. The test files are:

- `test_agent.py`: the four abilities, on the small backend in `tests/modules/agent_backend.py`
- `test_tool_loop.py`: limits, stalls, cuts and provider failure
- `test_grounding.py`
- `test_agent_tools.py`
- `test_incident_desk.py`
- `test_llm.py`: one contract suite over Ollama, hosted and the fake, plus the env switch and timeouts
- `test_llm_metering.py`
- `test_decisions.py`: one contract suite over Jev (on an `httpx.MockTransport` checking TypeSafe's schema), the LLM and the fallback, and real Jev under `integration`
- `test_triage.py`: screening and the grounding check, on `ScriptedDecisions`

Run them with:

```
uv run pytest tests/modules/test_agent.py tests/modules/test_tool_loop.py tests/modules/test_grounding.py \
  tests/modules/test_agent_tools.py tests/modules/test_incident_desk.py tests/modules/test_llm.py tests/modules/test_llm_metering.py tests/modules/test_decisions.py tests/modules/test_triage.py
```

Real models and Jev are opt-in with `uv run pytest -m integration`. That needs the LLM variables above, or `JEV_DECISION_MODEL_KEY`.

## Known limits

- **Time budget.** A run can overrun `timeout_s` only by its conclusion, which always gets at least `CONCLUDE_MIN_S` (15 s). A call that times out makes the agent unavailable for that run.
- **Drafting budget.** Only `limits.drafting.timeout_s` is used: a draft is one call, with that request timeout.
- **Grounding** checks where evidence came from, not what it says.
- **The cap doesn't stop the LLM decision answerer.** Past the daily cap, `LlmDecisionModel` still calls the LLM: the meter counts its tokens but doesn't refuse. That contradicts the `daily_tokens` comment ("only deterministic work and Jev continue").
- **"Jev is never the only one" isn't enforced.** `DecisionRoutes` says so, but a route of just `["jev"]` validates.
- **Full scans.** `get_job_profile` reads every job in the store.
