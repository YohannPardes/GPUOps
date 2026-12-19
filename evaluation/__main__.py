"""Runs the evaluation and writes its results: python -m evaluation --configs A B C D --repeats 2

B, C and D use every LLM the environment configures, chained as gpuops.container.llm_from_env does: Claude
(ANTHROPIC_API_KEY), an OpenAI-compatible API (LLM_MODEL, LLM_API_KEY) and Ollama (OLLAMA_URL, OLLAMA_MODEL).
C and D also need embeddings for the knowledge base: EMBEDDINGS_URL, EMBEDDINGS_MODEL, EMBEDDINGS_DIMENSION and
optionally EMBEDDINGS_API_KEY. A needs nothing."""

import argparse
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import yaml

from evaluation.case import case_maker, ingest_corpus
from evaluation.diagnosers import AgentDiagnoser, Diagnoser, PromptDiagnoser, RulesDiagnoser
from evaluation.run import run
from evaluation.scenario import SETS, load_sets
from evaluation.scoring import Score, render
from gpuops.container import llm_from_env
from gpuops.domain.agent import AgentLimits, Budget
from gpuops.domain.fleet import FleetConfig
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.openai_embedder import OpenAICompatEmbedder
from gpuops.knowledge.vector_store import InMemoryVectorStore
from gpuops.llm.anthropic import DEFAULT_MODEL as ANTHROPIC_MODEL
from gpuops.llm.metering import MeteredLlm, TokenLedger

ROOT = Path(__file__).parent
TITLES = {"dev": "Dev set: iterated on", "test": "Held-out test set: never tuned on"}
BUDGET = Budget(max_tool_calls=8, timeout_s=180, max_tokens=80_000)  # per investigation, for D
LIMITS = AgentLimits(
    incident={"info": BUDGET, "warning": BUDGET, "critical": BUDGET},
    question=BUDGET,
    drafting=BUDGET,
    daily_tokens=10_000_000,
)


class _NoEmbeddings(Embedder):
    """For runs without C or D: nothing is ever searched."""

    dimension = 1

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("this run has no embeddings: set EMBEDDINGS_URL to run C or D")


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> None:
    """Writes results.md (the tables) and scores.jsonl (one score per run) to --out. SystemExit when a requested
    configuration lacks its environment."""
    args = _parser().parse_args(argv)
    env = os.environ if env is None else env
    configs = set(args.configs)
    needs_knowledge = bool(configs & {"C", "D"})
    if needs_knowledge and "EMBEDDINGS_URL" not in env:
        raise SystemExit(
            "C and D search the knowledge base: set EMBEDDINGS_URL, EMBEDDINGS_MODEL and EMBEDDINGS_DIMENSION"
        )
    embedder: Embedder = _NoEmbeddings()
    if needs_knowledge:
        embedder = OpenAICompatEmbedder(
            env["EMBEDDINGS_URL"],
            env["EMBEDDINGS_MODEL"],
            int(env["EMBEDDINGS_DIMENSION"]),
            api_key=env.get("EMBEDDINGS_API_KEY", "EMPTY"),
        )
    knowledge = KnowledgeBase(TextConverter(), Chunker(1500), embedder, InMemoryVectorStore(), top_k=3)
    if needs_knowledge:
        ingest_corpus(knowledge, ROOT / "knowledge")

    ledger = TokenLedger(LIMITS.daily_tokens, lambda: datetime.now(UTC))
    diagnosers: list[Diagnoser] = [RulesDiagnoser()] if "A" in configs else []
    if configs - {"A"}:
        llm = MeteredLlm(llm_from_env(env), ledger)
        diagnosers += [PromptDiagnoser(llm, use_knowledge=False)] if "B" in configs else []
        diagnosers += [PromptDiagnoser(llm, use_knowledge=True)] if "C" in configs else []
        diagnosers += [AgentDiagnoser(llm, LIMITS, ledger)] if "D" in configs else []

    fleet = FleetConfig.model_validate(yaml.safe_load((ROOT / "fleet.yaml").read_text(encoding="utf-8")))
    sets = {
        name: [s for s in scenarios if not args.scenarios or s.id in args.scenarios]
        for name, scenarios in load_sets(ROOT, args.sets).items()
    }
    scores: dict[str, list[Score]] = {}
    with tempfile.TemporaryDirectory(prefix="gpuops-eval-") as workdir:
        make_case = case_maker(fleet, knowledge, Path(workdir))
        for name, scenarios in sets.items():
            if scenarios:
                done = run(diagnosers, scenarios, make_case, args.repeats, ledger)
                scores[name] = [s.model_copy(update={"split": name}) for s in done]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.jsonl").write_text(
        "".join(s.model_dump_json() + "\n" for done in scores.values() for s in done), encoding="utf-8"
    )
    # The LLMs llm_from_env chains, in its order
    models = [
        (env.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL) if env.get("ANTHROPIC_API_KEY") else None,
        env.get("LLM_MODEL") if env.get("LLM_API_KEY") else None,
        env.get("OLLAMA_MODEL") if env.get("OLLAMA_URL") else None,
    ]
    model = ", then ".join(m for m in models if m)
    header = (
        f"# Evaluation results\n\nRun {datetime.now(UTC):%Y-%m-%d %H:%M} UTC, "
        f"{sum(len(s) for s in sets.values())} scenarios, "
        f"{args.repeats} repeat(s), LLM: {model or 'none'}.\n\n"
    )
    sections = [f"## {TITLES[name]} ({len(sets[name])} scenarios)\n\n{render(done)}" for name, done in scores.items()]
    (out / "results.md").write_text(header + "\n".join(sections), encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    parser.add_argument("--configs", nargs="+", choices=["A", "B", "C", "D"], default=["A", "B", "C", "D"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS), help="dev, test or both")
    parser.add_argument("--scenarios", nargs="*", help="scenario ids; all by default")
    parser.add_argument("--out", default=str(ROOT / "results"))
    return parser


if __name__ == "__main__":
    main()
