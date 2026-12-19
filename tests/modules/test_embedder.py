"""Contract tests: one suite written against Embedder, run once per implementation,
then the OpenAI-compatible adapter's own HTTP behaviour (batching, retries, backend failures)."""

import hashlib
import json
import os
from collections.abc import Callable

import httpx
import pytest

from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.openai_embedder import EmbeddingError, OpenAICompatEmbedder
from tests.fakes import HashEmbedder

DIM = 4

Handler = Callable[[httpx.Request], httpx.Response]


def make_embedder(
    handler: Handler, batch_size: int = 32, max_retries: int = 0, sleeps: list[float] | None = None
) -> OpenAICompatEmbedder:
    """An embedder whose HTTP calls go to `handler` instead of the network, and whose waits are only recorded."""
    return OpenAICompatEmbedder(
        base_url="http://test/v1",
        model="m",
        dimension=DIM,
        batch_size=batch_size,
        max_retries=max_retries,
        api_key="k",
        transport=httpx.MockTransport(handler),
        sleep=(sleeps if sleeps is not None else []).append,
    )


def text_vectors(request: httpx.Request) -> httpx.Response:
    """A server whose vector depends on the text only, like a real model."""
    texts = json.loads(request.content)["input"]
    data = [
        {"index": i, "embedding": [float(b) for b in hashlib.md5(t.encode()).digest()[:DIM]]}
        for i, t in enumerate(texts)
    ]
    return httpx.Response(200, json={"data": data})


def server_embedder() -> OpenAICompatEmbedder:
    """A real embedding server, e.g. Ollama: EMBEDDINGS_URL=http://localhost:11434/v1 EMBEDDINGS_MODEL=nomic-embed-text
    EMBEDDINGS_DIMENSION=768."""
    url = os.environ.get("EMBEDDINGS_URL")
    if not url:
        pytest.skip("EMBEDDINGS_URL is not set")
    model, dimension = os.environ["EMBEDDINGS_MODEL"], int(os.environ["EMBEDDINGS_DIMENSION"])
    return OpenAICompatEmbedder(url, model, dimension, batch_size=2, api_key=os.environ.get("EMBEDDINGS_API_KEY"))


@pytest.fixture(params=["hash", "openai-compat", pytest.param("openai-compat-server", marks=pytest.mark.integration)])
def embedder(request: pytest.FixtureRequest) -> Embedder:
    if request.param == "hash":
        return HashEmbedder()
    if request.param == "openai-compat":
        return make_embedder(text_vectors, batch_size=2)
    return server_embedder()


def test_one_vector_per_text_in_order_each_of_the_dimension(embedder: Embedder) -> None:
    texts = ["disk full", "certificate expiry", "high latency"]

    vectors = embedder.embed(texts)

    assert len(vectors) == 3
    assert all(len(v) == embedder.dimension for v in vectors)
    # batching does not change a text's vector (up to a real model's float noise)
    assert all(v == pytest.approx(embedder.embed([t])[0], abs=1e-3) for v, t in zip(vectors, texts, strict=True))


def test_no_texts_give_no_vectors(embedder: Embedder) -> None:
    assert embedder.embed([]) == []


@pytest.mark.parametrize("blank", ["", "  \n"])
def test_a_blank_text_is_refused(embedder: Embedder, blank: str) -> None:
    with pytest.raises(ValueError):
        embedder.embed(["disk full", blank])


def vectors_by_index(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    data = [{"index": i, "embedding": [float(i)] * DIM} for i in range(len(texts))]
    return httpx.Response(200, json={"data": data[::-1]})  # reversed: the adapter must sort by index


def test_sends_openai_requests_in_batches_and_returns_vectors_in_input_order() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return vectors_by_index(request)

    vectors = make_embedder(handler, batch_size=2).embed(["a", "b", "c"])

    assert [v[0] for v in vectors] == [0.0, 1.0, 0.0]  # 2 batches: [a, b] then [c]
    assert [json.loads(r.content) for r in requests] == [
        {"model": "m", "input": ["a", "b"]},
        {"model": "m", "input": ["c"]},
    ]
    assert str(requests[0].url) == "http://test/v1/embeddings"
    assert requests[0].headers["Authorization"] == "Bearer k"


def test_no_texts_make_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert make_embedder(handler).embed([]) == []


def _raise_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(503),  # e.g. the server still loading the model
        _raise_connect_error,  # server down
        lambda request: httpx.Response(200, json={"oops": []}),  # body without "data"
        lambda request: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}),  # wrong dimension
        lambda request: httpx.Response(200, json={"data": []}),  # fewer vectors than texts
    ],
    ids=["http-503", "connection-refused", "malformed-body", "wrong-dimension", "missing-vector"],
)
def test_backend_failures_raise_embedding_error(handler: Handler) -> None:
    with pytest.raises(EmbeddingError):
        make_embedder(handler).embed(["disk full"])


def test_a_busy_or_failing_server_is_retried_with_growing_waits() -> None:
    # Ollama answers 503 while it loads the model; hosted APIs answer 429 when rate-limited
    answers = iter([httpx.Response(503), httpx.Response(429)])
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return next(answers, None) or vectors_by_index(request)

    vectors = make_embedder(handler, max_retries=2, sleeps=sleeps).embed(["disk full"])

    assert len(vectors) == 1
    assert len(sleeps) == 2 and sleeps[0] < sleeps[1]


def test_retries_stop_after_max_retries() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503)

    with pytest.raises(EmbeddingError):
        make_embedder(handler, max_retries=2).embed(["disk full"])
    assert len(requests) == 3


def test_a_client_error_is_not_retried() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400)

    with pytest.raises(EmbeddingError):
        make_embedder(handler, max_retries=2).embed(["disk full"])
    assert len(requests) == 1


def capture(seen: list[httpx.Request]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return text_vectors(request)

    return handler


@pytest.mark.parametrize("key", ["", None])
def test_without_an_api_key_no_authorization_header_is_sent(key: str | None) -> None:
    seen: list[httpx.Request] = []
    embedder = OpenAICompatEmbedder(
        "http://test/v1", "m", DIM, api_key=key, transport=httpx.MockTransport(capture(seen))
    )

    embedder.embed(["disk full"])

    assert "authorization" not in seen[0].headers  # an empty "Bearer " header is refused before it is sent


def test_an_api_key_is_sent_as_a_bearer_token() -> None:
    seen: list[httpx.Request] = []
    embedder = OpenAICompatEmbedder(
        "http://test/v1", "m", DIM, api_key="k", transport=httpx.MockTransport(capture(seen))
    )

    embedder.embed(["disk full"])

    assert seen[0].headers["authorization"] == "Bearer k"


def test_a_request_waits_up_to_the_timeout() -> None:
    seen: list[httpx.Request] = []
    embedder = OpenAICompatEmbedder(
        "http://test/v1", "m", DIM, timeout=300, transport=httpx.MockTransport(capture(seen))
    )

    embedder.embed(["disk full"])

    assert set(seen[0].extensions["timeout"].values()) == {300}
    assert embedder.timeout == 300


def test_the_default_timeout_covers_a_cold_model_load() -> None:
    assert OpenAICompatEmbedder("http://test/v1", "m", DIM).timeout >= 120  # Ollama loading a model takes over 30 s
