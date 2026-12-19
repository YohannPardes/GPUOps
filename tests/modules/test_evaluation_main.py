import json
from pathlib import Path

import pytest

from evaluation.__main__ import main


def test_the_rules_baseline_runs_without_any_environment(tmp_path: Path) -> None:
    main(["--configs", "A", "--scenarios", "oom-workstation", "healthy", "--out", str(tmp_path)], env={})
    scores = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    assert [(s["diagnoser"], s["scenario_id"]) for s in scores] == [
        ("A_rules", "oom-workstation"),
        ("A_rules", "healthy"),
    ]
    assert "A_rules" in (tmp_path / "results.md").read_text()


def test_a_configuration_without_its_environment_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="EMBEDDINGS_URL"):
        main(
            ["--configs", "C", "--out", str(tmp_path)],
            env={"LLM_MODEL": "m", "LLM_API_KEY": "k"},
        )


def test_the_results_name_the_llms_the_environment_configures(tmp_path: Path) -> None:
    # Nothing listens on port 9: the call fails at once, and the run still writes its results.
    env = {"ANTHROPIC_MODEL": "claude-x", "OLLAMA_URL": "http://127.0.0.1:9", "OLLAMA_MODEL": "qwen3:8b"}
    main(["--configs", "B", "--scenarios", "healthy", "--out", str(tmp_path)], env=env)
    header = (tmp_path / "results.md").read_text().splitlines()[2]
    assert "qwen3:8b" in header
    assert "claude-x" not in header  # no ANTHROPIC_API_KEY: Claude isn't used
