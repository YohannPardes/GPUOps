# Storage

`gpuops/storage` keeps the control plane's records and telemetry, so that a restart on the same database file loses nothing.

## Public interface

`gpuops/storage/base.py` defines one ABC per kind of record. `gpuops/storage/sqlite.py` holds the SQLite implementation of each.

| ABC | Holds | SQLite class | Used by |
|---|---|---|---|
| `MetricsStore` | Telemetry batches and bucketed history | `SqliteMetricsStore` | `FleetState`, `Monitor`, agent tools |
| `NodeStore` | Nodes from `fleet.yaml` and rented cloud nodes, with their status | `SqliteNodeStore` | `FleetState`, `CloudBurst`, `Monitor`, `RuleBook`, agent tools |
| `JobStore` | Every job ever submitted | `SqliteJobStore` | `Scheduler`, agent tools |
| `IncidentStore` | Incident reports | `SqliteIncidentStore` | `IncidentDesk`, the incident routes |
| `RuleStore` | The user's monitoring rules (built-in rules aren't stored) | `SqliteRuleStore` | `RuleBook` |
| `ActionStore` | Action proposals and their approval status | `SqliteActionStore` | `ActionService` |

Each SQLite class takes the database path, and all of them can share one file. Only `gpuops/container.py` chooses the implementations: `build_system(fleet, db_path, ...)` puts every store on the one file at `db_path`.

## Contracts

These rules are written in the ABC docstrings and checked by the contract tests.

- **Saving:** `save` and `upsert` replace any record with the same id. `get` and `find_by_key` return `None` for an unknown id or key.
- **Order:** lists come back in no particular order unless the docstring gives one. Callers that need an order must sort, as `Scheduler` does.
- **Filtering by status:** `JobStore.list` and `ActionStore.list` take `statuses`. `None` returns everything, and an empty list returns nothing.
- **Times:** times are compared as instants. A record saved at 12:00+02:00 is found by `since=10:00 UTC`.
- **Raw telemetry:**
  - `latest` returns the node's newest batch.
  - `recent(node_id, since)` returns raw batches at or after `since`, oldest first. This is what the rule engine reads.
- **History:**
  - `gpu_history` and `system_history` cover `[since, until]`, with both ends included.
  - Samples are grouped into buckets `step_s` seconds wide, starting at `since`. Each point carries the bucket's averages, plus maxima for memory, temperature and CPU.
  - A GPU point is `throttled` if any sample in its bucket was throttled.
  - Empty buckets are left out.
- **Pruning:** `prune(before)` deletes all telemetry collected before `before`, history included. It returns the number of batches deleted.
- **Incidents:** `IncidentStore.list` returns reports newest first, by `created_at`. Reports without `created_at` come last, and are left out when `since` is given.
- **Rules:** `RuleStore.delete` does nothing for an unknown id.
- **Idempotency keys:** `ActionStore.find_by_key` assumes one proposal per key. `ActionService` guarantees this, but the store doesn't enforce it.

`FleetState.accept` stamps each batch's `collected_at` with the control plane's clock before it calls `insert`. Stored telemetry times therefore don't depend on the node's clock.

## How SQLite stores it

- **Records** are kept whole as JSON in one `records` table, keyed by `(kind, id)`. Next to the JSON are the few columns the stores filter on: `status`, `key` and `created_at`, each indexed with `kind`.
- **Telemetry** is kept twice:
  - each batch whole, in `batches`, for `latest` and `recent`;
  - flattened into one row per GPU (`gpu_samples`) and one per node (`system_samples`), so that SQL can compute the bucketed history.
- **Times** are stored as Unix seconds. History points come back as UTC datetimes.
- **Connections:** each call opens its own short-lived connection, which keeps the stores thread-safe under FastAPI's thread pool. The database runs in WAL mode with `synchronous=NORMAL`, so readers and the writer don't block each other. A writer waits up to 10 s for the lock.
- **Pruning** deletes 5,000 rows per transaction (`PRUNE_CHUNK`) using `ts` indexes, so telemetry ingest keeps going while it runs.

## Config

The only setting is the database file path that `build_system` receives. There are no environment variables. Raw telemetry is kept 7 days (`TELEMETRY_RETENTION` in `gpuops/container.py`), which isn't configurable yet.

## Testing

```
uv run pytest tests/modules/test_storage.py
```

- **Contract tests:** the 16 tests in `tests/modules/test_storage.py` each run against every implementation:
  - the SQLite stores, on a fresh file per test;
  - the in-memory fakes in `tests/fakes.py`, which other modules' tests use.

  "Reopening" a store opens the same file again for SQLite, and returns the same instance for a fake. To add a backend, add its classes to `IMPLEMENTATIONS`, and to `PERSISTENT` if it keeps data on disk.
- **Canned stub:** `CannedMetrics` in `tests/fakes.py` returns canned data and isn't held to the contract.
- **System test:** `tests/e2e/test_restart.py` checks that jobs and rules survive a restart through the API.

## Known limits

- **Pruning:** the tick calls `prune` with a 7 day cutoff, and history older than that goes too. Nothing keeps a downsampled copy for longer.
- **Times without a timezone:** the domain models accept them. `latest` returns them as saved, but history returns aware UTC times, and comparing the two raises `TypeError`. On a machine not set to UTC, the stored instant also shifts. The fix is `AwareDatetime` in `gpuops/domain`.
- **Schema changes:** records are JSON with no schema version. If a domain model gains a required field, reading older rows fails, and so far the only fix is a fresh database.
- **List size:** lists have no limit or paging, and `JobStore.list()` with no statuses reads every job ever stored.
- **Idempotency keys** are not unique in the schema.
