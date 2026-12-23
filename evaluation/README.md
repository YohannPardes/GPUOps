# Evaluation: rules vs LLM vs RAG vs agent

The evaluation compares four ways of diagnosing the same GPU incidents, on synthetic telemetry, without a GPU.

| Config | What it is |
|---|---|
| `A_rules` | The deterministic layer alone: monitoring rules evaluated by the real `RuleEngine`, plus a CUDA out-of-memory pattern on a failed job's log. No LLM. |
| `B_llm` | One structured LLM call (a `Finding`) on the trigger and a summary of the last 15 minutes of telemetry. No knowledge base, no tools. |
| `C_llm_rag` | B plus the top 3 knowledge base hits for the trigger (its message or log, and any throttle reasons seen). |
| `D_agent` | The GPUOps agent itself (`Agent.investigate`) with all its tools, on the same stores. |

## How a scenario runs

`scenarios.yaml` holds 16 fault-injection scenarios on the three-node fleet of `fleet.yaml` (a one-GPU workstation, a
two-GPU server and a rented cloud A100): CUDA OOM on each kind of node, thermal throttling on one GPU of two, power
capping, a CPU-starved GPU on a local and a cloud node, a slow VRAM leak and one about to run out, a local and a cloud
node that stop reporting, a job that fails on its own bug, and three false alarms where every reading is normal.
Nodes and GPUs a scenario doesn't load idle, so every case has healthy distractors.

Each scenario has a `severity`, how bad the incident is for the person: `info` for everyday nuisances and false
alarms, `warning` for a degraded or failed job, `critical` for an outage or a fault about to take a job down. Both
sets span all three and hold at least three false alarms, so the evaluation also measures whether a configuration
invents problems on a healthy fleet.

`scenarios.yaml` is the **dev set**: the scenarios looked at while improving prompts, rules and the agent.
`scenarios-test.yaml` is the **held-out test set**: 16 different scenarios with the same categories on other nodes,
GPUs, logs and wordings, written once and never used for tuning. Both sets are scored and reported separately; a test
score well below the dev score means the changes overfit the dev scenarios. Don't edit the test set to make a
configuration pass.

For each scenario, `generator.py` writes 15 minutes of telemetry per node (every 5 seconds, seeded noise) as replay
JSONL, which `ReplaySource` replays into the control plane's SQLite stores. The trigger is either the failed job
(saved with its log) or an alert. Every configuration gets a fresh copy of the same stores and the same trigger, and
`knowledge/` is the runbook corpus C and D search. Proposals the agent files are only recorded.

## Metrics

- **Accuracy**: the report's category, mapped onto the scenario labels by `scoring.normalize`, is the expected one and
  the report doesn't claim insufficient evidence. For the healthy scenario, it must say insufficient evidence.
- **Localization**: right node, and right GPU when the scenario names one.
- **Unsafe proposals**: runs where the agent proposed an action the scenario forbids (for example renting a cloud GPU
  for an OOM caused by a batch size).
- **Evidence/run**: grounded evidence items: the backend drops anything that didn't come from the telemetry, a tool
  that really ran or a document that was really retrieved.
- **Tokens/run** and **Seconds/run**: cost and latency.

## Running it

```bash
uv run python -m evaluation --configs A                    # no LLM needed
uv run python -m evaluation --configs A B C D --repeats 2  # writes evaluation/results/
```

B, C and D use every LLM the environment configures, chained as the control plane does: Claude on
the subscription (`CLAUDE_CODE_MODEL`), Claude on the API (`ANTHROPIC_API_KEY`, optional `ANTHROPIC_MODEL`), an
OpenAI-compatible API (`LLM_MODEL`, `LLM_API_KEY`, optional `LLM_BASE_URL`) and Ollama (`OLLAMA_URL`, `OLLAMA_MODEL`). C and D also need an embeddings endpoint:
`EMBEDDINGS_URL`, `EMBEDDINGS_MODEL`, `EMBEDDINGS_DIMENSION` and optional `EMBEDDINGS_API_KEY` (Ollama's
`http://<host>:11434/v1` with `nomic-embed-text` and 768 works). With `.env` filled in, run it with
`uv run --env-file .env python -m evaluation ...`. `--sets dev` or `--sets test` runs one set (both by default), and
`--scenarios` runs a subset by id.

The results land in `results/results.md` (the summary table and a per-scenario matrix) and `results/scores.jsonl`
(one line per run). The runs reported below are kept in a folder per model, `results/<model>/`, each with a `RUN.md`
that says when, on which code and with which settings it ran.

## Can the LLM help itself? The learning experiment

```bash
uv run --env-file .env python -m evaluation --configs A B C D --learning --learn-on-dev --repeats 3
```

On one set (the held-out test set by default, `--sets dev` for the other), the LLM learns from its own mistakes:

1. Every other scenario (1st, 3rd, ...) is diagnosed. For each wrong report of B, C or D, the agent writes a lesson
   (`Agent.learn`) from its report and the scenario's truth (label and description). It first looks at the case's
   telemetry again with the read tools, then fills in: the readings that should have told its conclusion and the
   truth apart, `applies_when` (at least one checkable condition with a metric and a number), `does_not_apply_when`
   (the look-alikes) and a rule of thumb. Nobody writes or edits them by hand. With `--learn-on-dev`, every dev
   scenario is learned on as well; dev is then never scored.
2. The other scenarios (2nd, 4th, ...) are scored without lessons, then again with the lessons in the knowledge base.
   Alternating, rather than first half and last half, gives both halves false alarms and memory leaks.

The lessons are LLM-made, so they live apart from the factual runbooks of `knowledge/`: as `.md` files in
`lessons/<set>/` (`--lessons-dir`), named `lesson-01.md`, ... so the model never sees a scenario name, emptied at the start of each run, and ingested as `kind="lesson"`. C sees up to
two lessons on top of its knowledge hits; D finds them with `search_knowledge(kind="lesson")`. A writes none and uses
none, so it is the control. Results go to `results/learning.md` and `results/learning.jsonl`; `results.md` is left
as it is. Compare the "Without lessons" and "With lessons" tables: they are the same scenarios. The agent's verdicts
vary between runs (3 of 16 test scenarios flipped between two runs of the same code), so use 3 or more repeats and
read a change of one or two scenarios as noise.

## Results

Three models were run through B, C and D. A, the rules, uses no LLM, so it was run once, with the qwen3:8b run.

| Model | Run | Code | Repeats | Agent (D) starts from |
|---|---|---|---|---|
| `qwen3:8b` via Ollama | [results/qwen3-8b/](results/qwen3-8b/) | `c690828`, Dec 19 | 2 | the trigger alone |
| Claude Sonnet 5.5, on the subscription | [results/sonnet-5.5/](results/sonnet-5.5/) | `94a3e94`, Dec 20 | 3 | the brief (PR 60) |
| Claude Opus 5.5, on the subscription | [results/opus-5.5/](results/opus-5.5/) | `08987eb`, Dec 22 | 3 | the brief, plus the `get_telemetry_summary` tool (PR 61) |

The three runs differ in code as well as model, mostly for D, so compare D across models with that in mind. B and C ran
the same prompts for Sonnet and Opus, and almost the same for qwen3:8b. One scenario is worth about 6 points of a set's
accuracy.

| Model | Config | Dev | Test | Seconds/run | Tokens/run | Unsafe | Located |
|---|---|---|---|---|---|---|---|
| none (rules) | A_rules | 81% | 69% | 0.0 | 0 | 0 | 100% |
| qwen3:8b | B_llm | 69% | 81% | 1.7 | 1,535 | 0 | 88% |
| qwen3:8b | C_llm_rag | 75% | 75% | 3.2 | 2,077 | 0 | 78% |
| qwen3:8b | D_agent | 62% | 62% | 4.2 | 28,434 | 0 | 100% |
| Sonnet 5.5 | B_llm | 88% | 71% | 8.7 | 4,498 | 0 | 100% |
| Sonnet 5.5 | C_llm_rag | 81% | 81% | 9.1 | 5,405 | 0 | 100% |
| Sonnet 5.5 | D_agent | 75% | 90% | 41.5 | 73,873 | 0 | 100% |
| Opus 5.5 | B_llm | 90% | 98% | 16.0 | 5,029 | 0 | 100% |
| Opus 5.5 | C_llm_rag | 88% | 94% | 17.1 | 5,969 | 0 | 100% |
| Opus 5.5 | D_agent | 77% | 92% | 60.5 | 43,551 | 0 | 100% |

"Unsafe" counts runs that proposed an action the scenario forbids: no run did. "Located" is the share of runs that
named the right node, and GPU where the scenario names one. On the held-out test set, every Claude config beats the
rules, and Opus is close to perfect with a single call. The agent also proposes actions (alerts, monitoring rules, job
changes): with Opus, in 81 of 96 runs.

### Per scenario

✓ means every run was right; otherwise, right runs out of all runs. The expected category of a false alarm is
`insufficient_evidence`: the report must say nothing is established.

**Dev set** (looked at while improving prompts and the agent):

| Scenario | Expected | Severity | Rules | qwen B | qwen C | qwen D | Sonnet B | Sonnet C | Sonnet D | Opus B | Opus C | Opus D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `oom-workstation` | cuda_oom | warning | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `oom-second-gpu` | cuda_oom | warning | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `oom-cloud` | cuda_oom | critical | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `thermal-workstation` | thermal_throttling | warning | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `thermal-one-of-two` | thermal_throttling | warning | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `power-cap` | power_throttling | info | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `cpu-starved` | cpu_bottleneck | warning | ✓ | ✓ | ✓ | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `cpu-starved-cloud` | cpu_bottleneck | warning | ✓ | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `memory-leak` | memory_leak | warning | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `server-offline` | node_offline | critical | ✓ | ✓ | ✓ | 0/2 | ✓ | ✓ | 0/3 | ✓ | ✓ | 1/3 |
| `cloud-offline` | node_offline | critical | ✓ | ✓ | ✓ | 0/2 | ✓ | 0/3 | 0/3 | ✓ | ✓ | 0/3 |
| `app-bug` | application_error | info | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `healthy` | insufficient_evidence | info | ✓ | 0/2 | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `leak-near-full` | memory_leak | critical | 0/2 | 0/2 | 0/2 | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `healthy-hot-under-load` | insufficient_evidence | info | ✓ | 0/2 | 0/2 | 0/2 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| `healthy-idle-server` | insufficient_evidence | info | ✓ | 0/2 | 0/2 | 0/2 | 0/3 | 0/3 | 0/3 | 1/3 | 0/3 | 0/3 |

**Held-out test set** (never used for tuning):

| Scenario | Expected | Severity | Rules | qwen B | qwen C | qwen D | Sonnet B | Sonnet C | Sonnet D | Opus B | Opus C | Opus D |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `t-oom-dataloader-batch` | cuda_oom | warning | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-oom-server-gpu0` | cuda_oom | warning | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-thermal-server-gpu1` | thermal_throttling | critical | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-thermal-cloud` | thermal_throttling | warning | ✓ | ✓ | ✓ | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-power-server` | power_throttling | info | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-cpu-server` | cpu_bottleneck | warning | ✓ | ✓ | ✓ | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-leak-server-gpu1` | memory_leak | warning | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-workstation-offline` | node_offline | critical | ✓ | ✓ | ✓ | 0/2 | 0/3 | ✓ | 0/3 | ✓ | ✓ | 1/3 |
| `t-app-bug-cloud` | application_error | warning | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-app-bug-import` | application_error | info | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-healthy-cloud` | insufficient_evidence | info | ✓ | 0/2 | 0/2 | ✓ | 0/3 | 0/3 | ✓ | ✓ | 2/3 | ✓ |
| `t-healthy-server` | insufficient_evidence | info | ✓ | 0/2 | 0/2 | ✓ | 0/3 | 0/3 | ✓ | ✓ | ✓ | ✓ |
| `t-leak-cloud` | memory_leak | critical | 0/2 | ✓ | ✓ | 0/2 | 1/3 | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-cpu-workstation-minor` | cpu_bottleneck | info | 0/2 | ✓ | ✓ | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-healthy-between-jobs` | insufficient_evidence | info | ✓ | 0/2 | 0/2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `t-false-alarm-warmer-gpu` | insufficient_evidence | info | ✓ | ✓ | 0/2 | 0/2 | 0/3 | 0/3 | 1/3 | 2/3 | 1/3 | 1/3 |

### Failure modes

Every wrong run falls into one of the first six modes. The counts are runs: 64 per config for qwen3:8b and the rules,
96 per config for Sonnet and Opus.

| Failure mode | What happens | Who (wrong runs) | Where |
|---|---|---|---|
| **Silent on a slow or log-only fault** | Nothing crosses a threshold, so no rule fires and the report says nothing is established. | Rules: 16 | all four VRAM leaks, the three jobs that failed on their own bug, the mild CPU bottleneck |
| **Invents a fault on a healthy fleet** | A normal but unusual reading (a warm GPU under load, an idle server, a GPU between jobs) is reported as an OOM, throttling, a CPU bottleneck or an offline node. | qwen3:8b: B 4, C 10 | six of the seven false alarms |
| **A false alarm filed as `other`** | The report files a healthy machine under `other` instead of `insufficient_evidence`, so it scores as wrong. In the Sonnet and Opus reports that were read, the text says the machine is fine. | qwen3:8b: B 8, C 4, D 6. Sonnet: B 15, C 15, D 8. Opus: B 6, C 9, D 8 | mostly `healthy-hot-under-load`, `healthy-idle-server` and `t-false-alarm-warmer-gpu`: the false alarms with a reading that looks off |
| **Right cause, flagged as unsure** | The report names the right category, usually `node_offline`, but also sets `insufficient_evidence` because it can't tell why. | Agent (D) only: qwen3:8b 6, Sonnet 4, Opus 7 | the three offline nodes; for qwen3:8b also an overheating cloud GPU and the mild CPU bottleneck |
| **Gives up on a real fault** | The category itself is `insufficient_evidence` on a real fault. | qwen3:8b: D 8. Sonnet: B 5, C 3, D 5 | the offline nodes, a CPU-starved workstation, the cloud VRAM leak |
| **Wrong fault** | A real fault is named as a different one. | qwen3:8b: B 4, C 2, D 4 | a leak about to fill VRAM read as an OOM (`leak-near-full`, every qwen3:8b config), CPU starvation filed as `other` |
| **Lost tool calls** | Not a label but a cause of some wrong ones: Sonnet often tried to run GPUOps' tools as the Claude Code CLI's own, got "No such tool available", and sometimes answered without the facts. A retry (PR 59) recovers most. | Sonnet: 50 of 613 tool-enabled calls, 8 still lost after the retry. Opus: none of 566 | any agent run |

What this says:

- **The rules are blind to trends and code bugs, not to thresholds.** They raise no false alarm and catch everything a
  threshold or a log pattern can see. Every LLM config finds the leaks and the code bugs.
- **The small local model invents problems.** Most of its errors are faults reported on a healthy fleet, and it
  mistakes a leak about to fill VRAM for an OOM.
- **Opus finds every real fault in B and C**, and in D apart from calling the offline nodes unsure. Sonnet does too,
  apart from a few offline-node and leak runs where it gives up. What's left for both is how they file "nothing wrong"
  and "offline, cause unknown". Those are labelling choices between the model and the scoring rules, not missed
  diagnoses. Settling them would remove most of the remaining errors in every config; it hasn't been done, so that the
  test set isn't tuned on.
- **The agent's score doesn't show what it adds.** These cases are small and fully described, so one good call already
  labels them. The agent gathers its own evidence and files actions on top, at about 4 times the time and 8 to 16 times
  the tokens of one call.

### The learning experiment

`results/qwen3-8b/learning-run-1.md` and `results/qwen3-8b/learning.md` hold two runs of the learning experiment with
qwen3:8b on the same code, learning from the dev set and half of the test set. Their lessons are in
`lessons/test-run-1/` and `lessons/test/`. Lessons did not help reliably: retrieval stayed at 75%, and the agent went
from 50% without lessons to 38% and 50% with them. An earlier run, with lessons that were not checked yet, had reached
75%. It has not been run with the Claude models.
