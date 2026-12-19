"""The ingest command, through main only: the knowledge base it builds from config.yaml is replaced by one in memory."""

from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from gpuops.config import KnowledgeConfig
from gpuops.ingest import main
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import HashEmbedder
from tests.modules.test_config import valid


class Builder:
    """Builds one in-memory knowledge base and remembers what it was built from."""

    def __init__(self) -> None:
        self.kb = KnowledgeBase(TextConverter(), Chunker(1500), HashEmbedder(), InMemoryVectorStore(), top_k=20)
        self.config: KnowledgeConfig | None = None
        self.env: Mapping[str, str] | None = None

    def __call__(self, config: KnowledgeConfig, env: Mapping[str, str]) -> KnowledgeBase:
        self.config, self.env = config, env
        return self.kb


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    raw = valid()
    raw["knowledge"]["collection"] = "business"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_it_ingests_the_folder_into_the_configured_knowledge_base(
    config_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (folder := tmp_path / "docs").mkdir()
    (folder / "rb-disk.md").write_text("Disk full\n\nFree space on /var/log.")
    build = Builder()

    status = main([str(folder), "--config", str(config_file)], env={"EMBEDDINGS_API_KEY": "k"}, build=build)

    assert status == 0
    assert build.config is not None and build.config.collection == "business"
    assert build.env == {"EMBEDDINGS_API_KEY": "k"}
    assert [h.chunk.metadata.doc_id for h in build.kb.search("disk", k=1)] == ["rb-disk"]
    assert "rb-disk" in capsys.readouterr().out


def test_it_ingests_every_folder_given(config_file: Path, tmp_path: Path) -> None:
    (runbooks := tmp_path / "runbooks").mkdir()
    (runbooks / "rb-disk.md").write_text("Disk full\n\nFree space on /var/log.")
    (manuals := tmp_path / "knowledge").mkdir()
    (manuals / "nvidia-smi.md").write_text("nvidia-smi\n\nShows the GPU temperature.")
    build = Builder()

    status = main([str(runbooks), str(manuals), "--config", str(config_file)], env={}, build=build)

    assert status == 0
    assert {h.chunk.metadata.doc_id for h in build.kb.search("x", k=10)} == {"rb-disk", "nvidia-smi"}


def test_the_kind_option_sets_the_kind_of_unprefixed_files(config_file: Path, tmp_path: Path) -> None:
    (folder := tmp_path / "docs").mkdir()
    (folder / "manual.md").write_text("Manual\n\nHow to use the cluster.")
    build = Builder()

    main([str(folder), "--config", str(config_file), "--kind", "documentation"], env={}, build=build)

    [hit] = build.kb.search("cluster", k=1)
    assert hit.chunk.metadata.kind == "documentation"


def test_a_file_that_fails_makes_it_exit_with_an_error(
    config_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (folder := tmp_path / "docs").mkdir()
    (folder / "handbook.pdf").write_bytes(b"%PDF-1.7")

    assert main([str(folder), "--config", str(config_file)], env={}, build=Builder()) == 1
    assert "handbook" in capsys.readouterr().out


def test_a_missing_folder_is_refused(config_file: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main([str(tmp_path / "nope"), "--config", str(config_file)], env={}, build=Builder())
