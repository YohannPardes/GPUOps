"""The vector store on Qdrant."""

import uuid
import warnings
from collections.abc import Collection

from qdrant_client import QdrantClient, models

from gpuops.domain.knowledge import Chunk, Hit
from gpuops.knowledge.vector_store import VectorStore, check_search

# Qdrant point ids must be UUIDs: each chunk id maps to a fixed one, and the chunk id itself stays in the payload.
_POINT_NAMESPACE = uuid.UUID("5b0f6f1e-8d2a-4c47-9f3e-2a7c1d9e4b60")

# Payload fields that delete and the agent's searches filter on: indexed, so neither scans the whole collection.
_INDEXED_FIELDS = ("doc_id", "kind")


class QdrantVectorStore(VectorStore):
    """Chunks in one Qdrant collection, cosine distance. The collection is created on first use.
    Works with a server (QdrantClient(url=...)), a local folder (path=...) or in process (":memory:")."""

    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        self.client = client
        self.collection = collection
        if not client.collection_exists(collection):
            params = models.VectorParams(size=dimension, distance=models.Distance.COSINE)
            client.create_collection(collection, vectors_config=params)
        else:
            # an existing collection must match the embedder, or every upsert fails later
            existing = client.get_collection(collection).config.params.vectors
            if not isinstance(existing, models.VectorParams) or existing.size != dimension:
                raise ValueError(f"collection {collection!r} does not hold {dimension}-dimension vectors")

        with warnings.catch_warnings():  # in-process Qdrant warns that it ignores payload indexes
            warnings.simplefilter("ignore", UserWarning)
            for field in _INDEXED_FIELDS:  # a no-op when the index already exists
                client.create_payload_index(collection, f"metadata.{field}", models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        points = [
            models.PointStruct(id=_point_id(chunk.id), vector=vector, payload=chunk.model_dump(mode="json"))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        check_search(k, filters)
        points = self.client.query_points(
            self.collection, query=vector, limit=k, query_filter=_metadata_filter(filters or {}), with_payload=True
        ).points
        return [Hit(chunk=Chunk.model_validate(point.payload), score=point.score) for point in points]

    def delete(self, doc_id: str, keep: Collection[str] = ()) -> None:
        doc_filter = models.Filter(
            must=[models.FieldCondition(key="metadata.doc_id", match=models.MatchValue(value=doc_id))],
            must_not=[models.HasIdCondition(has_id=[_point_id(cid) for cid in keep])] if keep else None,
        )
        selector = models.FilterSelector(filter=doc_filter)
        self.client.delete(self.collection, points_selector=selector)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def _metadata_filter(fields: dict[str, str]) -> models.Filter | None:
    """Exact matches on DocMetadata fields, which sit under "metadata" in the payload."""
    if not fields:
        return None
    conditions: list[models.Condition] = [
        models.FieldCondition(key=f"metadata.{field}", match=models.MatchValue(value=value))
        for field, value in fields.items()
    ]
    return models.Filter(must=conditions)
