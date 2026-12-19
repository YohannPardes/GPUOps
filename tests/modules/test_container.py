"""build_dependencies: config.yaml, fleet.yaml and the environment pick the real implementations.
Building them needs no network; only the Docling case, which loads models, is opt-in."""

from pathlib import Path

import pytest

from gpuops.config import AppConfig
from gpuops.container import build_dependencies
from gpuops.domain.knowledge import Chunk, DocMetadata
from gpuops.domain.notifications import Notification
from gpuops.fleet.config import load_fleet
from tests.modules.test_config import valid

ROOT = Path(__file__).parents[2]
FLEET = load_fleet(ROOT / "fleet.yaml")
ENV = {"LLM_PROVIDER": "hosted", "LLM_MODEL": "some-model", "LLM_API_KEY": "sk-test"}
DIM = 8


def config(**knowledge: object) -> AppConfig:
    raw = valid()
    raw["knowledge"] |= {"qdrant_url": ":memory:", "dimension": DIM, "collection": "test"} | knowledge
    return AppConfig.model_validate(raw)


def test_the_knowledge_base_parts_follow_config() -> None:
    deps = build_dependencies(config(), FLEET, ENV)

    assert deps.embedder.dimension == DIM
    meta = DocMetadata(doc_id="rb-1", kind="runbook", source="internal", title="Disk full")
    deps.vector_store.upsert([Chunk(id="rb-1#0", text="disk full", metadata=meta)], [[1.0] * DIM])
    assert [h.chunk.id for h in deps.vector_store.search([1.0] * DIM, k=1)] == ["rb-1#0"]
    assert deps.converter.convert(b"Disk full: free space.", "text/plain")


def test_the_simulated_provider_is_there_only_when_fleet_yaml_enables_it() -> None:
    assert "simulated" in build_dependencies(config(), FLEET, ENV).cloud_providers

    off = FLEET.model_copy(deep=True)
    off.cloud.providers["simulated"].enabled = False
    assert "simulated" not in build_dependencies(config(), off, ENV).cloud_providers


def test_without_ntfy_notifications_go_nowhere_without_failing() -> None:
    deps = build_dependencies(config(), FLEET, ENV)
    deps.notifier.notify(Notification(severity="critical", title="GPU hot", text="91 C"))


def test_a_missing_llm_setting_is_refused() -> None:
    with pytest.raises(KeyError):
        build_dependencies(config(), FLEET, {"LLM_PROVIDER": "hosted"})


@pytest.mark.integration  # loads Docling and its models: uv sync --group docling
def test_docling_reads_pdfs_when_enabled() -> None:
    deps = build_dependencies(config(docling=True), FLEET, ENV)
    pdf = (ROOT / "tests" / "fixtures" / "knowledge" / "runbook_disk_full.pdf").read_bytes()
    assert deps.converter.convert(pdf, "application/pdf")
