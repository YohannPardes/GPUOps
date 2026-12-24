"""Reading config.yaml: how the control plane runs. Hardware lives in fleet.yaml and secrets in the environment."""

import os
from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from gpuops.domain.agent import AgentLimits
from gpuops.domain.decisions import DecisionRoutes, TriageConfig
from gpuops.domain.jobs import SchedulingConfig


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, gt=0, lt=65536)
    tick_interval_s: float = Field(default=5, gt=0)  # how often the background loop runs one tick


class KnowledgeConfig(BaseModel):
    """Where the knowledge base embeds and stores its chunks."""

    embeddings_url: str  # any OpenAI-compatible /embeddings API, e.g. Ollama's http://host:11434/v1
    embeddings_model: str
    dimension: int = Field(gt=0)  # of the model's vectors
    embeddings_timeout_s: float = Field(default=120, gt=0)  # per request; covers a cold Ollama loading its model
    qdrant_url: str  # ":memory:" keeps the vectors in this process
    collection: str = "gpuops"
    docling: bool = False  # PDF and DOCX through Docling, in a worker process; needs `uv sync --group docling`


class LlmConfig(BaseModel):
    """What every LLM call may produce."""

    max_output_tokens: int = Field(default=4096, gt=0)  # per answer, so a runaway model stops
    think: bool | None = False  # Ollama's thinking mode (e.g. qwen3); None: the model's own default


class AppConfig(BaseModel):
    fleet_file: Path
    database: Path  # the SQLite file
    server: ServerConfig = ServerConfig()
    agent: AgentLimits
    scheduling: SchedulingConfig = SchedulingConfig()
    decisions: DecisionRoutes = DecisionRoutes()
    triage: TriageConfig = TriageConfig()
    knowledge: KnowledgeConfig
    llm: LlmConfig = LlmConfig()


def load_config(path: Path, env: Mapping[str, str] = os.environ) -> AppConfig:
    """Parse and validate the file. Raises pydantic.ValidationError when it is invalid.
    Relative fleet_file and database paths are read next to the config file, not from the working directory.
    GPUOPS_QDRANT_URL and GPUOPS_EMBEDDINGS_URL, when set, replace the file's addresses: compose.yaml sets them."""
    config = AppConfig.model_validate(yaml.safe_load(path.read_text()))
    services = {"qdrant_url": env.get("GPUOPS_QDRANT_URL"), "embeddings_url": env.get("GPUOPS_EMBEDDINGS_URL")}
    knowledge = config.knowledge.model_copy(update={field: url for field, url in services.items() if url})
    # an absolute path stays as it is: joining onto it gives it back
    return config.model_copy(
        update={
            "fleet_file": path.parent / config.fleet_file,
            "database": path.parent / config.database,
            "knowledge": knowledge,
        }
    )
