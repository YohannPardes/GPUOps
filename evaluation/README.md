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
(one line per run).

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

## What the results show

`results/results.md` holds a run of all four configurations with `qwen3:8b` via Ollama, on the dev and the test set, with
the accuracy by severity. Rules catch every fault a threshold or a log pattern can see, never raise a false alarm, and
miss VRAM leaks and jobs that failed on their own bugs. One LLM call and retrieval find most of those too, but invent
problems on healthy fleets. The agent is the weakest with this small model. No hosted model has been evaluated yet.

`results/learning-run-1.md` and `results/learning.md` hold two runs of the learning experiment with the same model and code,
learning from the dev set and half of the test set. Their lessons are in `lessons/test-run-1/` and `lessons/test/`. Lessons
did not help reliably: retrieval stayed at 75%, and the agent went from 50% without lessons to 38% and 50% with them. An
earlier run, with lessons that were not checked yet, had reached 75%.
