# Actions and cloud burst

Two small packages that work together. `gpuops/actions` decides which actions wait for a person and runs each one at most once. `gpuops/fleet/cloud` lists, rents and stops cloud GPUs within the fleet's limits. Renting only ever happens as an approved `provision_node` action.

## Approval policy (`gpuops/actions/policy.py`)

`permission_for(kind)` returns `"approval"` or `"auto"`. Only the kind of action decides, never what the agent claims.

| Needs a person's approval | Runs on its own |
|---|---|
| `cancel_job`, `move_job`, `change_job_importance`, `provision_node`, `stop_node` | `schedule_job`, `create_monitoring_rule`, `send_notification` |

The kinds are the `ActionKind` literal in `gpuops/domain/actions.py`. A local `schedule_job` runs on its own. Using the cloud needs approval because it goes through `provision_node`.

## ActionService (`gpuops/actions/service.py`)

`ActionService(store, notifier, handlers, clock, new_id=uuid4)`. `handlers` maps each `ActionKind` to an `ActionHandler`: a function that takes the `ActionProposal`, does the work and raises when it fails. `build_system` gives every kind one handler that matches on the action's type and calls the scheduler, `CloudBurst`, the rule book or the notifier.

What to do is a typed `Action` (in `gpuops/domain/actions.py`): a union of `ScheduleJob`, `CancelJob`, `MoveJob`, `ChangeJobImportance`, `ProvisionNode`, `StopNode`, `CreateMonitoringRule` and `SendNotification`, told apart by their `kind`. `ActionProposal.action` holds it, and `ActionProposal.kind` reads it from there.

| Method | Contract |
|---|---|
| `propose(action, reason, incident_id=None, idempotency_key=None)` | Without a key, the key is a hash of the action and its incident, so the same action proposed again for the same incident is filed once. Returns the existing proposal when the key was already filed, unchanged. Otherwise the policy sets its permission. An `approval` proposal sends one notification, with the proposal's id in `action_ids` (the Approve/Reject buttons), and is saved as `pending`. An `auto` proposal is saved as `approved` without a notification. The request is sent *before* the proposal is saved: if it raises `NotificationFailed`, nothing is filed, so the next `propose` with that key asks again. |
| `proposals(status=None)` | Every proposal, or those with this status, oldest first. |
| `approve(id)` / `reject(id)` | `pending` becomes `approved` or `rejected`. Raises `ActionNotFound` for an unknown id and `NotPending` for any other status. The API maps these to 404 and 409. |
| `run_approved()` | Marks every `approved` proposal `executing`, then runs its handler. The result is `executed`, or `failed` with `error` set. A failure is logged and reported in a notification without `action_ids`. A kind with no handler fails with `no handler for <kind>`. Returns the proposals it ran. |

Statuses (`ApprovalStatus`): `pending → approved | rejected`, then `approved → executing → executed | failed`.

**At most once.** A proposal is claimed as `executing` before its handler starts, and only `approved` proposals are picked up. A run cut short by a crash therefore stays `executing` and is never retried.

**Threads.** One `threading.Lock` serialises every read-then-write: filing, approve, reject, and the claim. Two Telegram taps, or a tap racing the tick, give exactly one decision. Handlers run outside the lock. This holds within one process only. Several processes would need an atomic claim in `ActionStore`.

## Cloud providers (`gpuops/fleet/cloud/`)

`CloudProvider` (in `base.py`) is an ABC with a `name`.

| Method | Contract |
|---|---|
| `offers(requirement)` | `CloudOffer`s that meet the `GpuRequirement`: VRAM per GPU, at least that many GPUs, `models` if given, and `max_cost_per_hour` if given. Cheapest first, each with a unique `offer_id`. |
| `offer(offer_id)` | One of its offers as listed right now, or `None` if it is gone. |
| `provision(offer)` | Rents the offer and returns a `cloud` `Node` with status `provisioning`, its provider, its cost, and one GPU per offered GPU, indexed from 0. It becomes `online` once its node agent reports. |
| `nodes()` | Machines rented from this provider, stopped ones included. |
| `stop(node_id)` / `terminate(node_id)` | Stop keeps the node with status `stopped`. Terminate removes it. Both raise `KeyError` for an unknown id. |

Implementations:
- `SimulatedProvider(offers, catalog)` rents imaginary machines instantly and keeps them in memory only. Its offers are fleet.yaml's `cloud.providers.simulated.offers`, and `catalog` (`gpu_models`) gives their VRAM. Offer ids are `<model>-x<gpus>-<index>`.
- `CachedProvider(inner, ttl_s, clock)` wraps any provider. It keeps each requirement's offers for `ttl_s` seconds and clears them after a `provision`, so a tick doesn't call a remote API for every queued job. `offer(offer_id)` always asks the inner provider, because it is checked right before renting.
- **There is no RunPod adapter yet.** `fleet.yaml` lists a `runpod` provider, but nothing implements it, and a config entry without a provider object is simply ignored.

## CloudBurst (`gpuops/fleet/cloud/burst.py`)

`CloudBurst(providers, config, nodes)`. `providers` must be keyed by each provider's `name`, otherwise it raises `ValueError`. `config` is the `cloud` section of fleet.yaml, and `nodes` is the `NodeStore`.

| Method | Contract |
|---|---|
| `cheapest_offer(spec)` | The cheapest offer across *enabled* providers that holds the job: `estimated_vram_gb` per GPU, `gpus`, the provider's `allowed_models`, and the lower of the job's `max_cost_per_hour` and the fleet budget left. Returns `None` if `allow_cloud` is false, if `max_nodes` cloud nodes that aren't stopped are already rented, or if nothing fits. A provider whose `offers` raises is logged and skipped. |
| `could_hold(spec)` | Whether a job could ever burst, ignoring what is rented now. `False` means reject the job. `True` with no `cheapest_offer` means wait for a node to stop. |
| `offers(requirement)` | What could be rented now within fleet.yaml: enabled providers, their allowed models, and the room left under `max_nodes` and `max_cost_per_hour`. Cheapest first, empty when nothing more may be rented. The agent's `list_cloud_offers` tool reads this. |
| `provision(provider, offer_id)` | Finds the offer again by its id, so its current price is the one checked. Raises `OfferUnavailable` if it is gone, or its provider is disabled or its model isn't allowed. Checks `max_nodes` and `max_cost_per_hour` again, raising `OverCloudLimits` if the offer no longer fits. Then it rents and upserts the node. |
| `stop(node_id)` | Stops a rented node and records it as `stopped`, after which it no longer counts against the limits. Raises `KeyError` for an unknown or local node. |

## BurstPlanner (`gpuops/fleet/cloud/planner.py`)

`BurstPlanner(scheduler, burst, actions)` turns jobs waiting for a cloud node into rental proposals. The tick calls `plan()` after each scheduler cycle.

- For each queued job the scheduler placed `"cloud"`, it proposes a `ProvisionNode` for `cheapest_offer(spec)`, with the job's id. The key is `burst:<job id>:<resume count>`, so there is one proposal per run of the job.
- `provision_node` needs approval, so nothing is rented until a person approves it.
- If a person rejects the rental, the job is cancelled.
- A job with no offer right now, because the cloud limits are used up, keeps waiting.

## Config (fleet.yaml, `cloud:`)

```yaml
cloud:
  max_nodes: 2              # rented nodes that aren't stopped
  max_cost_per_hour: 3.0    # USD, all those nodes together
  idle_stop_minutes: 15     # declared, not used yet
  providers:
    simulated:
      enabled: true         # default true
      allowed_models: []    # empty: any model in gpu_models
      offers:               # simulated provider only
        - {model: a100-80gb, gpus: 1, cost_per_hour: 1.6}
```

Every model named there must exist in `gpu_models`. `FleetConfig` checks this when it loads.

## How to test

```
uv run pytest tests/modules/test_action_policy.py tests/modules/test_actions.py tests/modules/test_cloud.py tests/modules/test_cloud_burst.py tests/modules/test_burst_planner.py
```

- `test_cloud.py` is the `CloudProvider` contract suite. A new provider joins the `provider` fixture's params and must pass the same tests. A real one (RunPod) runs under the `integration` marker.
- `test_cloud_burst.py` ends with the module end to end: an offer becomes a `provision_node` proposal, and the node is rented only after approval.
- These tests use `FakeClock`, `RecordingNotifier`, `InMemoryActionStore` and `InMemoryNodeStore` from `tests/fakes.py`. Nothing touches the network.

## Known limits

- No RunPod adapter. Only the simulated provider can rent.
- Handlers run on the tick's thread, so a slow real rental would hold up the tick.
- `idle_stop_minutes` is unused, and `CloudBurst` never calls `terminate`. `ProvisionNode` records the job it was rented for, but nothing uses that once the node is rented.
- `SimulatedProvider` forgets its nodes on restart, so `nodes()` can't reconcile them.
