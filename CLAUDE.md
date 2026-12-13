# GPUOps: how we build

## Test-driven, piece by piece
Every change follows red, green, refactor:
1. **Declare** the piece first: its class or function signature, its input and output models, and a docstring. The body raises `NotImplementedError`.
2. **Write its unit tests** in `tests/unit/`, mirroring `gpuops/` (`gpuops/scheduler/placement.py` is tested in `tests/unit/scheduler/test_placement.py`). Run them and check they fail on that `NotImplementedError` or on an assertion, never on an import error or a broken fixture.
3. **Implement** the least code that makes them pass.
4. **Refactor** while they stay green.

No production code is written without a failing test that asks for it. A bug fix starts with a test that reproduces the bug.

## Two kinds of tests
- `tests/unit/`: one module at a time. Its collaborators are replaced by the fakes in `tests/fakes.py`, which grow as new ABCs appear. Unit tests are fast and deterministic: no network, no GPU, no real LLM, no sleeping (use `FakeClock`).
- `tests/e2e/`: contract tests through the HTTP API and `build_system`. They depend only on routes, status codes, the models in `gpuops/api/schemas.py` and `gpuops/domain/`, and `tests/e2e/fleet.yaml`. They must not depend on tool names, prompts, internal classes or the order of work inside a cycle. A failing e2e test that a piece of work should fix must turn green with that work.

## Design rules
- SOLID. Every swappable part (LLM, telemetry source, cloud provider, notifier, embedder, vector store, executor) is an ABC. Only `gpuops/container.py` picks implementations.
- No GPU names or numbers in code. They come from `fleet.yaml`.
- Keep code minimal and readable, and add a short comment where the logic isn't obvious.

## Before every commit
`uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest`

Ruff and mypy must pass. Every unit test of an implemented piece must pass. The only tests allowed to fail are the ones for pieces that are still declared but not built, and they must fail on `NotImplementedError`.
