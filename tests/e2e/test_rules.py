"""Plain-language monitoring rules: the LLM drafts once, the backend validates, the rule engine runs without the LLM."""

from typing import Any

from tests.e2e.conftest import MakeE2E

ASK = "If training runs with GPU under 30% and CPU over 90% for 5 minutes, notify me"


def draft(metric: str = "gpu_utilization_pct") -> dict[str, Any]:
    """What the model answers when asked for a rule, whatever schema the backend asks for."""
    return {
        "name": "GPU starved by the data pipeline",
        "conditions": [
            {"metric": metric, "op": "<", "threshold": 30, "for_s": 300},
            {"metric": "cpu_pct", "op": ">", "threshold": 90, "for_s": 300},
        ],
        "only_while_job_running": True,
        "severity": "warning",
        "action": "notify",
    }


def test_a_plain_language_rule_fires_later_without_calling_the_llm(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(answers=[draft()])

    response = e2e.client.post("/api/rules/from-text", json={"text": ASK})
    assert response.status_code == 201
    rule = response.json()
    assert rule["created_by"] == "user"
    assert rule["id"] in [r["id"] for r in e2e.client.get("/api/rules").json()]
    calls_to_draft = e2e.llm.calls

    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="training", estimated_vram_gb=10)
    e2e.settle()
    e2e.report_job("workstation", job.id, "running")
    e2e.push_for(seconds=330, util=23.0, cpu=97.0)
    e2e.settle()

    fired = [a for a in e2e.notifier.alerts if a.rule_id == rule["id"]]
    assert len(fired) == 1
    assert fired[0].node_id == "workstation"
    assert e2e.llm.calls == calls_to_draft  # the rule engine itself never calls the LLM


def test_a_drafted_rule_that_does_not_validate_is_refused(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(answers=[draft(metric="gpu_vibes")])

    response = e2e.client.post("/api/rules/from-text", json={"text": ASK})

    assert response.status_code == 422
    assert [r for r in e2e.client.get("/api/rules").json() if r["created_by"] == "user"] == []
