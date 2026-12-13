"""A node agent reports, the fleet view follows, and a silent node raises an alert. No LLM involved."""

from tests.e2e.conftest import AUTH, MakeE2E, telemetry


def test_telemetry_shows_up_in_the_fleet_view(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([])  # no LLM calls allowed
    e2e.push(util=87.0, vram_used_gb=24.1, temp=59.0)

    node = e2e.node("workstation")
    assert node is not None
    assert node["status"] == "online"
    gpu = node["gpus"][0]
    assert gpu["model"] == "rtx-5090"
    assert gpu["utilization_pct"] == 87.0
    assert round(gpu["memory_used_mb"] / 1024, 1) == 24.1


def test_telemetry_from_an_undeclared_node_or_without_token_is_refused(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([])  # no LLM calls allowed
    stranger = e2e.client.post("/api/telemetry", json=telemetry("not-in-fleet-yaml", e2e.clock()), headers=AUTH)
    no_token = e2e.client.post("/api/telemetry", json=telemetry("workstation", e2e.clock()))

    assert stranger.status_code == 404
    assert no_token.status_code == 401
    assert e2e.node("not-in-fleet-yaml") is None


def test_a_node_that_stops_reporting_goes_offline_and_alerts_once(make_e2e: MakeE2E) -> None:
    e2e = make_e2e([])  # no LLM calls allowed
    e2e.push_for(seconds=10)
    e2e.clock.advance(20)  # longer than heartbeat_timeout_s (15)
    e2e.tick()
    e2e.clock.advance(5)
    e2e.tick()  # still silent: the same anomaly must not alert twice

    assert e2e.node("workstation")["status"] == "offline"  # type: ignore[index]
    alerts = [a for a in e2e.notifier.alerts if a.node_id == "workstation"]
    assert len(alerts) == 1
    assert alerts[0].severity == "critical"
    assert e2e.llm.calls == 0
