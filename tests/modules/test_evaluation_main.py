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
            env={"LLM_PROVIDER": "hosted", "LLM_MODEL": "m", "LLM_API_KEY": "k"},
        )
