# Tests and development

Every change is test-driven: declare the piece, write its tests and see them fail, implement it, then refactor.
The full workflow and design rules are in [CLAUDE.md](../CLAUDE.md).

## Run them

```sh
uv sync
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest   # before every commit
uv run --env-file .env pytest -m integration    # opt-in: real LLMs, Telegram, Jev, Qdrant, embeddings
uv run pytest -m hardware                       # opt-in: a real GPU (NVML) or SSH machine
```

The default run needs no GPU, no LLM and no network, and takes about a minute.

## Two levels, both contract tests

Neither level looks inside the code it tests: it calls the public interface and checks only what it promises.

| Level | Where | What it covers |
|---|---|---|
| Module tests | `modules/test_<module>.py` | One module on its own. A module with an ABC has one suite run against every implementation, so a new implementation must pass the same tests. Collaborators are the fakes in `fakes.py`, and time is a `FakeClock`. |
| System tests | `e2e/` | The whole control plane through the HTTP API and `build_system`, on the fleet in `e2e/fleet.yaml`. They depend only on routes, status codes and the API and domain models, never on prompts or tool names. |

Implementations that need the outside world (Claude, Ollama, Telegram, Jev, Qdrant, Docling's PDF models, NVML,
SSH) run the same suites under the `integration` or `hardware` markers.
