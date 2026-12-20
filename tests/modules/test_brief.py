"""The brief an investigation starts from, through its public interface, on the agent's small backend."""

import json
from dataclasses import replace

from gpuops.agent.brief import TELEMETRY, brief
from gpuops.domain.monitoring import Anomaly
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.modules.agent_backend import FAILED, NOW, RecordingProposals, make_backend

SLOW = Anomaly(
    rule_id="gpu-idle",
    node_id="workstation",
    gpu_index=0,
    severity="warning",
    started_at=NOW,
    message="GPU underutilized while CPU saturated",
)


class DownEmbedder(Embedder):
    dimension = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise ConnectionError("the embedder can't be reached")


def test_the_brief_summarizes_every_nodes_recent_telemetry() -> None:
    [node] = brief(make_backend(RecordingProposals()), SLOW).telemetry

    assert node["node_id"] == "workstation" and node["status"] == "online"
    assert node["cpu_pct"]["max"] == 97
    assert node["gpus"][0]["index"] == 0 and node["gpus"][0]["utilization_pct"]["mean"] == 23


def test_the_brief_holds_the_knowledge_hits_for_the_trigger() -> None:
    for about in (SLOW, FAILED):
        assert [h.chunk.metadata.doc_id for h in brief(make_backend(RecordingProposals()), about).hits] == [
            "rb-dataloader"
        ]


def test_a_knowledge_base_that_cannot_be_searched_gives_a_brief_without_hits() -> None:
    down = KnowledgeBase(TextConverter(), Chunker(max_length=300), DownEmbedder(), InMemoryVectorStore(), top_k=3)
    got = brief(replace(make_backend(RecordingProposals()), knowledge=down), SLOW)

    assert got.hits == [] and got.telemetry


def test_the_brief_reads_as_the_telemetry_then_each_document_by_id() -> None:
    text = brief(make_backend(RecordingProposals()), SLOW).text()

    assert TELEMETRY in text and '"node_id": "workstation"' in text
    assert "rb-dataloader" in text and "raise num_workers" in text
    json.dumps(text)  # plain text, ready for a prompt
