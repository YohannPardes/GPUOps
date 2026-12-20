import json
import os
import subprocess
import sys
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


def test_the_results_name_the_subscription_llm_first(tmp_path: Path) -> None:
    # No such command: the call fails at once, and the run still writes its results.
    env = {"CLAUDE_CODE_MODEL": "sonnet", "CLAUDE_CODE_COMMAND": "no-such-claude-cli"}
    main(["--configs", "B", "--scenarios", "healthy", "--out", str(tmp_path)], env=env)
    header = (tmp_path / "results.md").read_text().splitlines()[2]
    assert "LLM: claude-code sonnet" in header


def test_the_results_are_utf8_whatever_the_platform_encoding(tmp_path: Path) -> None:
    # Windows writes text in its code page by default; an ASCII locale stands in for it here.
    run = f"""
from evaluation.__main__ import main
env = {{"OLLAMA_URL": "http://127.0.0.1:9", "OLLAMA_MODEL": "qwen3:8b-\\u00e9t\\u00e9"}}
main(["--configs", "B", "--scenarios", "healthy", "--out", {str(tmp_path)!r}], env=env)
"""
    locale = {"LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"}
    done = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", run], env=os.environ | locale, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert "qwen3:8b-\u00e9t\u00e9" in (tmp_path / "results.md").read_text(encoding="utf-8")
    assert (tmp_path / "scores.jsonl").read_text(encoding="utf-8")


def test_each_scenario_set_is_scored_and_reported_on_its_own(tmp_path: Path) -> None:
    main(["--configs", "A", "--scenarios", "healthy", "t-healthy-cloud", "--out", str(tmp_path)], env={})
    scores = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    assert [(s["scenario_id"], s["split"]) for s in scores] == [("healthy", "dev"), ("t-healthy-cloud", "test")]
    results = (tmp_path / "results.md").read_text()
    assert results.index("Dev set") < results.index("healthy") < results.index("Held-out test set")
    assert results.index("Held-out test set") < results.index("t-healthy-cloud")


def test_a_run_can_take_the_held_out_set_alone(tmp_path: Path) -> None:
    main(["--configs", "A", "--sets", "test", "--out", str(tmp_path)], env={})
    scores = [json.loads(line) for line in (tmp_path / "scores.jsonl").read_text().splitlines()]
    assert scores and {s["split"] for s in scores} == {"test"}
    assert "Dev set" not in (tmp_path / "results.md").read_text()


def test_the_learning_experiment_needs_an_llm_to_write_lessons(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="LLM"):
        main(["--configs", "A", "--learning", "--out", str(tmp_path)], env={})


def test_the_learning_experiment_writes_its_lessons_apart_from_the_runbooks(tmp_path: Path) -> None:
    # Nothing listens on port 9: every LLM call fails, so no lesson is written, and the run still reports
    env = {"OLLAMA_URL": "http://127.0.0.1:9", "OLLAMA_MODEL": "qwen3:8b"}
    lessons = tmp_path / "lessons"
    args = ["--configs", "A", "B", "--learning", "--scenarios", "t-oom-dataloader-batch", "t-oom-server-gpu0"]
    main([*args, "--lessons-dir", str(lessons), "--out", str(tmp_path)], env=env)
    scores = [json.loads(line) for line in (tmp_path / "learning.jsonl").read_text().splitlines()]
    assert {(s["split"], s["scenario_id"]) for s in scores} == {
        ("learned-on", "t-oom-dataloader-batch"),
        ("without-lessons", "t-oom-server-gpu0"),
        ("with-lessons", "t-oom-server-gpu0"),
    }
    assert lessons.is_dir() and list(lessons.glob("*.md")) == []
    results = (tmp_path / "learning.md").read_text(encoding="utf-8")
    assert results.index("Without lessons") < results.index("With lessons")
    assert not (tmp_path / "results.md").exists()  # the dev and test results are left as they are


def test_the_learning_experiment_can_also_learn_from_the_dev_set(tmp_path: Path) -> None:
    env = {"OLLAMA_URL": "http://127.0.0.1:9", "OLLAMA_MODEL": "qwen3:8b"}
    args = ["--configs", "B", "--learning", "--learn-on-dev", "--scenarios", "healthy", "t-oom-server-gpu0"]
    main([*args, "--lessons-dir", str(tmp_path / "lessons"), "--out", str(tmp_path)], env=env)
    scores = [json.loads(line) for line in (tmp_path / "learning.jsonl").read_text().splitlines()]
    # the one test scenario given is the first of its half, so it is learned on; nothing of dev is ever scored
    assert {(s["split"], s["scenario_id"]) for s in scores} == {
        ("learned-on", "healthy"),
        ("learned-on", "t-oom-server-gpu0"),
    }
