"""Embeddings over HTTP from any OpenAI-compatible /embeddings endpoint."""

import time
from collections.abc import Callable

import httpx

from gpuops.knowledge.embedder import Embedder


class EmbeddingError(Exception):
    """The embedding backend failed (unreachable, error response, malformed output)."""


# Worth another try: rate-limited, or the server is busy or still loading the model (Ollama answers 503).
_RETRY_STATUSES = {429, 500, 502, 503, 504}


class OpenAICompatEmbedder(Embedder):
    """Calls an OpenAI-compatible /embeddings endpoint: Ollama (base_url ".../v1"), vLLM, TEI or a hosted API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        batch_size: int = 32,
        timeout: float = 120.0,  # a cold Ollama loads the model before its first answer
        max_retries: int = 2,
        api_key: str | None = None,  # None or "": no Authorization header (Ollama needs none)
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = timeout
        self._sleep = sleep
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout,
            # the transport retries connection failures (server down, refused); _post retries busy answers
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
            response = self._post({"model": self.model, "input": texts})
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

    def _post(self, body: dict[str, object]) -> httpx.Response:
        """POST /embeddings, retrying a busy server up to max_retries times with doubling waits (0.5 s, 1 s, ...)."""
        for attempt in range(self.max_retries + 1):
            response = self._client.post("/embeddings", json=body)
            if response.status_code not in _RETRY_STATUSES or attempt == self.max_retries:
                break
            self._sleep(0.5 * 2**attempt)
        return response.raise_for_status()
