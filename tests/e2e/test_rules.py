"""Plain-language monitoring rules: the LLM drafts once, the backend validates, the rule engine runs without the LLM."""

from langchain_core.messages import AIMessage

from tests.e2e.conftest import MakeE2E
from tests.fakes import tool_call

ASK = "If training runs with GPU under 30% and CPU over 90% for 5 minutes, notify me"


def drafted_rule(metric: str = "gpu_utilization_pct") -> AIMessage:
    return tool_call(
        "MonitoringRule",
        name="GPU starved by the data pipeline",
        conditions=[
            {"metric": metric, "op": "<", "threshold": 30, "for_s": 300},
            {"metric": "cpu_pct", "op": ">", "threshold": 90, "for_s": 300},
        ],
        only_while_job_running=True,
        severity="warning",
        action="notify",
    )


def test_a_plain_language_rule_fires_later_without_calling_the_llm(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([drafted_rule()])

    response = e2e.client.post("/api/rules/from-text", json={"text": ASK})
    assert response.status_code == 201
    rule = response.json()
    assert rule["created_by"] == "user"
    assert e2e.llm.calls == 1

    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="training", estimated_vram_gb=10)
    e2e.tick()
    e2e.report_job("workstation", job["id"], "running")
    e2e.push_for(seconds=330, util=23.0, cpu=97.0)
    e2e.tick()

    fired = [a for a in e2e.notifier.alerts if a.rule_id == rule["id"]]
    assert len(fired) == 1
    assert fired[0].node_id == "workstation"
    assert e2e.llm.calls == 1  # the rule engine itself never calls the LLM


def test_a_drafted_rule_that_does_not_validate_is_refused(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([drafted_rule(metric="gpu_vibes")])

    response = e2e.client.post("/api/rules/from-text", json={"text": ASK})

    assert response.status_code == 422
    assert [r for r in e2e.client.get("/api/rules").json() if r["created_by"] == "user"] == []
