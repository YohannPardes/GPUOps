import httpx

from gpuops.knowledge.embedder import Embedder


class EmbeddingError(Exception):
    """The embedding backend failed (unreachable, error response, malformed output)."""


class OpenAICompatEmbedder(Embedder):
    """Calls an OpenAI-compatible /embeddings endpoint: Ollama (base_url ".../v1"), vLLM, TEI or a hosted API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        batch_size: int = 32,
        timeout: float = 30.0,
        max_retries: int = 2,
        api_key: str = "EMPTY",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError
