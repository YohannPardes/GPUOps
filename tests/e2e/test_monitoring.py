"""A node agent reports, the fleet view follows, and a silent node raises an alert. No LLM involved."""

from tests.e2e.conftest import AUTH, FLEET, MakeE2E, telemetry


def test_telemetry_shows_up_in_the_fleet_view(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(util=87.0, vram_used_gb=24.0, temp=59.0)

    node = e2e.node("workstation")
    assert node is not None
    assert node.status == "online"
    [gpu] = node.gpus
    assert gpu.model == "rtx-5090"
    assert gpu.vram_total_gb == FLEET.gpu_models["rtx-5090"].vram_gb
    assert gpu.utilization_pct == 87.0
    assert gpu.memory_used_mb == 24.0 * 1024
    assert gpu.temperature_c == 59.0


def test_telemetry_is_refused_without_token_or_from_anything_undeclared(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    post = e2e.client.post
    no_token = post("/api/telemetry", json=telemetry("workstation", e2e.clock()))
    stranger = post("/api/telemetry", json=telemetry("not-in-fleet-yaml", e2e.clock()), headers=AUTH)
    unknown_gpu = post("/api/telemetry", json=telemetry("workstation", e2e.clock(), gpu_index=7), headers=AUTH)

    assert no_token.status_code == 401
    assert stranger.status_code == 404
    assert unknown_gpu.status_code == 404
    assert e2e.node("not-in-fleet-yaml") is None


def test_a_node_that_stops_reporting_goes_offline_and_alerts_once(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push_for(seconds=10)
    e2e.settle()
    assert e2e.notifier.sent == []  # healthy node: nothing to say

    e2e.clock.advance(FLEET.defaults.heartbeat_timeout_s + 5)
    e2e.settle()
    e2e.clock.advance(5)
    e2e.settle()  # still silent: the same problem must not alert twice

    assert e2e.node("workstation").status == "offline"  # type: ignore[union-attr]
    assert len([n for n in e2e.notifier.sent if n.severity == "critical" and n.node_id == "workstation"]) == 1
    assert e2e.llm.calls == 0
