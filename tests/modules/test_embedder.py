import json
from collections.abc import Callable

import httpx
import pytest

from gpuops.knowledge.openai_embedder import EmbeddingError, OpenAICompatEmbedder

DIM = 4

Handler = Callable[[httpx.Request], httpx.Response]


def make_embedder(handler: Handler, batch_size: int = 32) -> OpenAICompatEmbedder:
    """An embedder whose HTTP calls go to `handler` instead of the network."""
    return OpenAICompatEmbedder(
        base_url="http://test/v1",
        model="m",
        dimension=DIM,
        batch_size=batch_size,
        max_retries=0,
        api_key="k",
        transport=httpx.MockTransport(handler),
    )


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


def test_blank_text_is_refused() -> None:
    with pytest.raises(ValueError):
        make_embedder(vectors_by_index).embed(["disk full", "  "])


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
