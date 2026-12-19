"""Loads business documents into the configured knowledge base: the one the control plane searches.

uv run --env-file .env python -m gpuops.ingest docs/runbooks docs/knowledge --config config.yaml
"""

import argparse
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import get_args

from gpuops.config import KnowledgeConfig, load_config
from gpuops.container import build_knowledge
from gpuops.domain.knowledge import DocKind
from gpuops.knowledge.folder import MEDIA_TYPES, ingest_folder
from gpuops.knowledge.knowledge_base import KnowledgeBase

KnowledgeBuilder = Callable[[KnowledgeConfig, Mapping[str, str]], KnowledgeBase]


def main(
    argv: list[str] | None = None, env: Mapping[str, str] | None = None, build: KnowledgeBuilder = build_knowledge
) -> int:
    """Ingests the folders, prints one line per file, and returns 1 if any file failed, else 0."""
    parser = argparse.ArgumentParser(prog="gpuops.ingest", description=__doc__.splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+", help=f"read recursively: {', '.join(MEDIA_TYPES)} files")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    kinds = [k for k in get_args(DocKind) if k != "incident"]  # incidents come from investigations
    parser.add_argument("--kind", choices=kinds, default="runbook", help="for files not named policy-* or profile-*")
    args = parser.parse_args(argv)
    for folder in args.folders:
        if not folder.is_dir():
            parser.error(f"{folder} is not a folder")

    knowledge = build(load_config(args.config).knowledge, os.environ if env is None else env)
    results = [r for folder in args.folders for r in ingest_folder(knowledge, folder, args.kind)]
    for r in results:
        print(f"{r.doc_id}: {r.chunks} chunks" if r.error is None else f"{r.doc_id}: FAILED, {r.error}")
    failed = sum(r.error is not None for r in results)
    print(f"{len(results) - failed} ingested, {failed} failed")
    if any(r.error and "UnsupportedMediaType" in r.error for r in results):
        print("PDF and DOCX need knowledge.docling: true in config.yaml and `uv sync --group docling`.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
