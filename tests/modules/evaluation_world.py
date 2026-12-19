"""The evaluation's bundled fleet, scenarios and corpus, with fakes for the embedder, for its module tests."""

import tempfile
from pathlib import Path

import yaml

from evaluation.case import CaseMaker, ingest_corpus
from evaluation.case import case_maker as make_cases
from evaluation.scenario import load_scenarios
from gpuops.domain.fleet import FleetConfig
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import HashEmbedder

ROOT = Path(__file__).parents[2] / "evaluation"
FLEET = FleetConfig.model_validate(yaml.safe_load((ROOT / "fleet.yaml").read_text()))
SCENARIOS = {s.id: s for s in load_scenarios(ROOT / "scenarios.yaml")}


def corpus() -> KnowledgeBase:
    knowledge = KnowledgeBase(TextConverter(), Chunker(1500), HashEmbedder(), InMemoryVectorStore(), top_k=3)
    ingest_corpus(knowledge, ROOT / "knowledge")
    return knowledge


_SHARED: CaseMaker | None = None


def case_maker() -> CaseMaker:
    """Fresh cases for every test, sharing one recording of each scenario's telemetry across the test session."""
    global _SHARED
    if _SHARED is None:
        _SHARED = make_cases(FLEET, corpus(), Path(tempfile.mkdtemp(prefix="gpuops-eval-")))
    return _SHARED
