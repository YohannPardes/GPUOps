import time
from collections.abc import Callable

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
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            # retries only cover connection failures (server down, refused), not 5xx responses
            transport=transport or httpx.HTTPTransport(retries=max_retries),
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if any(not text.strip() for text in texts):
            raise ValueError("cannot embed empty or whitespace-only text")  # a caller bug, not a backend failure
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.post("/embeddings", json={"model": self.model, "input": texts})
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors: list[list[float]] = [item["embedding"] for item in data]
        except httpx.HTTPError as exc:  # connection, timeout, 4xx/5xx
            raise EmbeddingError(f"embedding request failed: {exc}") from exc
        except (KeyError, TypeError, ValueError) as exc:  # the body is not the expected JSON shape
            raise EmbeddingError(f"malformed embedding response: {exc}") from exc

        if len(vectors) != len(texts):
            raise EmbeddingError(f"expected {len(texts)} vectors, got {len(vectors)}")
        if any(len(v) != self.dimension for v in vectors):
            # usually a config mismatch: the model served is not the one configured
            raise EmbeddingError(f"expected {self.dimension}-dimension vectors")
        return vectors
