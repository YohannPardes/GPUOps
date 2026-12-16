"""The control plane keeps its records in its database: a restart on the same file loses nothing."""

from typing import Any

from tests.e2e.conftest import MakeE2E


def by_id(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The API promises no order for rules."""
    return sorted(rules, key=lambda r: r["id"])


def test_jobs_and_rules_survive_a_restart(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(
        answers=[
            {
                "name": "hot GPU",
                "conditions": [{"metric": "gpu_temperature_c", "op": ">", "threshold": 85}],
                "severity": "warning",
                "action": "notify",
            }
        ]
    )
    job = e2e.submit(name="training", estimated_vram_gb=10)
    created = e2e.client.post("/api/rules/from-text", json={"text": "tell me when the GPU passes 85 C"})
    assert created.status_code == 201, created.text
    rule = created.json()
    rules_before = e2e.client.get("/api/rules").json()

    restarted = make_e2e()  # a new process on the same database file

    assert restarted.job(job.id).spec == job.spec
    assert rule["id"] in [r["id"] for r in restarted.client.get("/api/rules").json()]
    assert by_id(restarted.client.get("/api/rules").json()) == by_id(rules_before)


def test_the_fleet_view_after_a_restart_still_shows_the_last_telemetry(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(util=61.0)

    restarted = make_e2e()

    [gpu] = restarted.node("workstation").gpus  # type: ignore[union-attr]
    assert gpu.utilization_pct == 61.0
