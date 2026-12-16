"""Plain-language job requests: the agent drafts a JobSpec, nothing runs until the user submits it."""

from typing import Any

from gpuops.domain.jobs import JobSpec
from tests.e2e.conftest import MakeE2E

ASK = "Run my wav2vec2 training tonight, it needs about 22 GB, importance 3, it saves checkpoints"


def drafted(**overrides: Any) -> dict[str, Any]:
    """What the model answers when asked for a job, whatever schema the backend asks for."""
    spec = {
        "name": "wav2vec2-training",
        "command": ["python", "train.py"],
        "estimated_vram_gb": 22,
        "importance": 3,
        "checkpointable": True,
    }
    return spec | overrides


def test_a_drafted_job_is_returned_for_confirmation_and_not_submitted(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(answers=[drafted()])

    response = e2e.client.post("/api/jobs/from-text", json={"text": ASK})

    assert response.status_code == 200
    spec = JobSpec.model_validate(response.json())
    assert spec.estimated_vram_gb == 22
    assert spec.importance == 3
    assert e2e.client.get("/api/jobs").json() == []  # a draft is only a proposal

    confirmed = e2e.client.post("/api/jobs", json=spec.model_dump(mode="json"))  # the user confirms it as is
    assert confirmed.status_code == 201


def test_a_drafted_job_that_does_not_validate_is_refused(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(answers=[drafted(estimated_vram_gb=-5, importance=9)])

    response = e2e.client.post("/api/jobs/from-text", json={"text": ASK})

    assert response.status_code == 422
    assert e2e.client.get("/api/jobs").json() == []
