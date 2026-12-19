"""The evaluation's bundled fleet, scenarios and corpus, with fakes for the embedder, for its module tests."""

from pathlib import Path

import yaml

from evaluation.case import Case, CaseMaker, build_case, ingest_corpus
from evaluation.scenario import Scenario, load_scenarios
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


def case_maker(workdir: Path) -> CaseMaker:
    knowledge = corpus()
    made = iter(range(10_000))

    def make(scenario: Scenario) -> Case:
        folder = workdir / f"case-{next(made)}"
        folder.mkdir()
        return build_case(scenario, FLEET, knowledge, folder)

    return make
