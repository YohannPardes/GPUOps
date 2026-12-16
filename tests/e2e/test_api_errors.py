"""The error answers the API documents: unknown records, decisions taken twice, and a model that can't be reached."""

from tests.e2e.conftest import AUTH, MakeE2E


def test_unknown_records_are_not_found(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    client = e2e.client

    assert client.get("/api/jobs/no-such-job").status_code == 404
    assert client.get("/api/incidents/no-such-incident").status_code == 404
    assert client.post("/api/actions/no-such-action/approve").status_code == 404
    assert client.post("/api/actions/no-such-action/reject").status_code == 404
    assert client.delete("/api/rules/no-such-rule").status_code == 404
    status = {"status": "running", "log_tail": []}
    assert client.post("/api/nodes/workstation/jobs/no-such-job/status", json=status, headers=AUTH).status_code == 404


def test_built_in_rules_cannot_be_deleted(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    builtin = [r for r in e2e.client.get("/api/rules").json() if r["created_by"] == "builtin"]
    assert builtin

    assert e2e.client.delete(f"/api/rules/{builtin[0]['id']}").status_code == 409
    assert builtin[0] in e2e.client.get("/api/rules").json()


def test_a_user_rule_can_be_deleted(make_e2e: MakeE2E) -> None:
    rule = {"name": "hot", "conditions": [{"metric": "gpu_temperature_c", "op": ">", "threshold": 85}]}
    e2e = make_e2e(answers=[rule | {"severity": "warning", "action": "notify"}])
    created = e2e.client.post("/api/rules/from-text", json={"text": "tell me when the GPU passes 85 C"}).json()

    assert e2e.client.delete(f"/api/rules/{created['id']}").status_code == 204
    assert created["id"] not in [r["id"] for r in e2e.client.get("/api/rules").json()]


def test_node_routes_need_the_token(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    wrong = {"Authorization": "Bearer not-the-token"}

    assert e2e.client.get("/api/nodes/workstation/assignments").status_code == 401
    assert e2e.client.get("/api/nodes/workstation/assignments", headers=wrong).status_code == 401


def test_a_model_that_cannot_be_reached_is_unavailable_and_nothing_is_saved(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(down=True)

    assert e2e.client.post("/api/jobs/from-text", json={"text": "train tonight"}).status_code == 503
    assert e2e.client.post("/api/rules/from-text", json={"text": "tell me when hot"}).status_code == 503
    assert e2e.client.post("/api/questions", json={"question": "Why is it slow?"}).status_code == 503
    assert [r for r in e2e.client.get("/api/rules").json() if r["created_by"] == "user"] == []
    assert e2e.client.get("/api/jobs").json() == []
