# Monitoring: rules and alerts

Watches the fleet's telemetry with rules and alerts the administrator when one fires. Once a rule exists it runs
with no LLM: the LLM is only used once, to turn a plain-language request into a rule.

Code: `gpuops/monitoring/` (rules, engine, monitor), `gpuops/notify/` (channels), and the models in
`gpuops/domain/monitoring.py` and `gpuops/domain/notifications.py`.

## Pieces

| Piece | File | Job |
|---|---|---|
| `Condition`, `RuleDraft`, `MonitoringRule`, `Anomaly` | `domain/monitoring.py` | The rule and what it raises |
| `RuleDrafter` | `monitoring/drafter.py` | Plain language to a `RuleDraft`: one structured LLM call |
| `RuleBook` | `monitoring/rule_book.py` | Built-in rules plus the user's rules, which live in a `RuleStore` |
| `RuleEngine` | `monitoring/rule_engine.py` | Pure evaluation of rules on telemetry: no I/O, no LLM |
| `Monitor` | `monitoring/monitor.py` | One pass: reads telemetry, runs the engine, sends alerts |
| `Notifier` (ABC), `NotificationFailed` | `notify/base.py` | A channel to the administrator |
| `NotificationRouter` | `notify/router.py` | Sends to each channel what reaches its lowest severity |
| `NtfyNotifier` | `notify/ntfy.py` | Push alerts to a phone through ntfy |

`TelegramBot` (`gpuops/telegram/bot.py`) is also a `Notifier`; it is documented with the Telegram module.

## Rules

A rule (`MonitoringRule`) has:
- `conditions`: one or more, all of which must hold. Each condition has a `metric`, an `op` (`>`, `>=`, `<`
  or `<=`), a `threshold`, and `for_s`, how long it must hold (default 0, meaning the latest sample).
- `node_id` and `gpu_index`: where it applies. `None` means every node or every GPU.
- `only_while_job_running`: if set, the rule only counts while a job runs on that GPU.
- `severity` (`info`, `warning` or `critical`), and `action`: `notify` sends an alert, `investigate` hands the
  anomaly to the caller.
- `cooldown_s` (default 600): the shortest time between two alerts of the rule on the same node and GPU.
- `id`, and `created_by` (`builtin` or `user`).

Metrics: `gpu_utilization_pct`, `gpu_memory_used_pct`, `gpu_temperature_c`, `gpu_power_w`, `gpu_throttled` (1 if
the GPU reports any throttle reason, else 0) are measured per GPU. `cpu_pct`, `ram_used_pct` and
`node_heartbeat_age_s` are measured per node. Percent thresholds must be between 0 and 100.

Built-in rules come from `fleet.yaml`. There is one, `builtin-node-silent`: a node that has sent nothing for
more than `defaults.heartbeat_timeout_s` raises a critical alert. Built-in rules can't be deleted.

## Public interface and contracts

**`RuleBook(store, drafter, builtin, nodes)`**
- `list()`: built-in rules first, then the user's.
- `add_from_text(text)`: drafts the rule, gives it a fresh 12-character id, and saves it with
  `created_by="user"`. It raises `InvalidRuleDraft` and saves nothing when the draft doesn't validate, or when it
  names a node or GPU that isn't in the `NodeStore`.
- `delete(rule_id)`: raises `BuiltinRuleProtected` for a built-in rule and `UnknownRule` for an unknown id.

**`RuleDrafter(llm).draft(text)`** makes one structured-output call and returns a `RuleDraft`. It raises
`InvalidRuleDraft` when the answer doesn't validate.

**`RuleEngine(max_gap_s).evaluate(rules, telemetry, busy_gpus, now)`** returns the anomalies that start now.
- `telemetry` maps each node to its recent batches, oldest first. An empty list means the node has never been
  heard from.
- A condition holds when it is true on every sample covering its last `for_s` seconds. Coverage starts at the
  last sample at or before the start of the window. The window isn't covered, so the condition doesn't hold,
  when history doesn't reach back that far, or when two samples, or the latest sample and `now`, are more than
  `max_gap_s` apart. So readings from a node that went silent never fire a rule.
- `node_heartbeat_age_s` is measured at `now`, from the latest sample, and is infinite for a node never heard
  from.
- Each (rule, node, GPU) fires once when its conditions start to hold, and stays quiet while they keep
  holding. If the conditions clear and come back, it fires again once `cooldown_s` has passed since the last
  alert.
- `busy_gpus` holds the (node, GPU) pairs that are running a job. A rule only about the node counts the node as
  busy if any of its GPUs is.
- GPU rules apply to the GPUs in the node's latest batch.

**`Monitor(rules, metrics, nodes, notifier, clock, max_gap_s).check(busy_gpus)`**
- Watches every node in the `NodeStore` except those `provisioning` or `stopped`.
- It reads only the telemetry that arrived since the last pass and keeps it in memory, reaching back as far as
  the longest rule window plus `max_gap_s`. A new rule that reaches further makes it re-read the store.
- It sends one `Notification` for each anomaly of a `notify` rule. That notification carries `rule_id`,
  `node_id`, the severity, a title such as "Node stopped reporting on ws", and since when the condition has
  held, with the observed values.
- It returns every anomaly, so the caller can investigate the ones from `investigate` rules.
- A `NotificationFailed` is logged and doesn't stop the other alerts.

**`Notifier.notify(notification)`** delivers the notification, or raises `NotificationFailed`.

**`NotificationRouter([(channel, lowest_severity), ...])`** sends to each channel whose lowest severity is at
or below the notification's. It tries every channel, then raises the first failure if any failed. It works
with no channels.

**`NtfyNotifier(topic_url, token=None, client=None)`** posts the text to the topic.
- The title goes in a header, RFC 2047-encoded when it isn't ASCII.
- Severity sets the priority: `info` is 3, `warning` 4 and `critical` 5.
- An optional token is sent as a bearer token.
- An HTTP error or an error status becomes `NotificationFailed`. The default client times out after 10 s.

## Config and environment

- `fleet.yaml`: `defaults.heartbeat_timeout_s` sets the built-in heartbeat rule, and is the value to pass as
  `max_gap_s`.
- User rules are stored through `RuleStore` (`gpuops/storage/`).
- ntfy: the topic URL and optional token are constructor arguments. `build_system` doesn't wire them yet, so
  there is no setting for them. The integration test reads `NTFY_TOPIC_URL` and `NTFY_TOKEN`.
- API (declared in `gpuops/api/routes/rules.py`, not implemented yet): `GET /api/rules`,
  `POST /api/rules/from-text` (201, or 422 for an invalid draft), and `DELETE /api/rules/{id}` (204, 404
  unknown, 409 built-in).

## How to test

```
uv run pytest tests/modules/test_rule_engine.py tests/modules/test_rule_book.py \
  tests/modules/test_rule_drafter.py tests/modules/test_monitor.py tests/modules/test_notify.py
NTFY_TOPIC_URL=https://ntfy.sh/<your-topic> uv run pytest -m integration tests/modules/test_notify.py
```

- The module tests use `FakeLlm`, `FakeClock`, `InMemoryMetricsStore`, `InMemoryNodeStore`,
  `InMemoryRuleStore`, `RecordingNotifier` and `FailingNotifier` from `tests/fakes.py`, plus the samples in
  `tests/modules/samples.py`.
- `test_notify.py` runs one `Notifier` contract over the router and ntfy, and ntfy talks to an in-process
  `httpx.MockTransport`.
- System tests: `tests/e2e/test_rules.py` and `tests/e2e/test_monitoring.py`. They stay red until
  `build_system` is built.

## Known limits

- Not wired yet: `build_system` and the rule routes raise `NotImplementedError`, so nothing calls
  `Monitor.check` yet.
- Two classes draft rules: `RuleDrafter` and `Agent.draft_rule`. The architecture thread is merging them.
- `RuleDrafter` only turns a `ValueError` into `InvalidRuleDraft`, so a model refusal or an empty answer escapes
  as another error.
- Windows and heartbeats use the node's `collected_at`, so a node whose clock drifts can look silent or alive
  when it isn't.
- The engine's alert state is in memory, so after a restart a condition that still holds alerts once more.
- A GPU missing from a node's latest batch is no longer checked, and no rule notices that it's gone.
- Notifications are sent one at a time on the caller's thread, with no retry and no grouping, so a slow channel
  slows the pass down.
