"""Qdrant vector store wrapper supporting :memory:, local disk, and remote server modes."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from cognitiverag.config import CognitiveRAGConfig, QdrantMode


def _to_uuid(raw_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))


class QdrantVectorStore:
    """Manages Qdrant collections for document chunks, episodic memories, and semantic concepts."""

    def __init__(self, config: CognitiveRAGConfig, vector_dim: Optional[int] = None) -> None:
        self.config = config
        self.dim = vector_dim or config.embedding_dim
        if config.qdrant_mode == QdrantMode.REMOTE:
            self.client = QdrantClient(url=config.qdrant_url, api_key=config.qdrant_api_key)
        elif config.qdrant_mode == QdrantMode.LOCAL:
            self.client = QdrantClient(path=config.qdrant_path)
        else:
            self.client = QdrantClient(":memory:")
        self._ensured: set[str] = set()

    def ensure_collection(self, collection: str) -> None:
        if collection in self._ensured:
            return
        existing = {c.name for c in self.client.get_collections().collections}
        if collection not in existing:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        self._ensured.add(collection)

    def upsert(
        self,
        collection: str,
        ids: List[str],
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self.ensure_collection(collection)
        points = [
            PointStruct(
                id=_to_uuid(pid),
                vector=vec,
                payload={**pl, "_raw_id": pid},
            )
            for pid, vec, pl in zip(ids, vectors, payloads)
        ]
        self.client.upsert(collection_name=collection, points=points)

    def search(
        self,
        collection: str,
        query_vector: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        self.ensure_collection(collection)
        q_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
                if v is not None
            ]
            if conditions:
                q_filter = Filter(must=conditions)

        if hasattr(self.client, "query_points"):
            resp = self.client.query_points(
                collection_name=collection,
                query=query_vector,
                limit=top_k,
                query_filter=q_filter,
            )
            hits = resp.points
        else:
            hits = self.client.search(
                collection_name=collection,
                query_vector=query_vector,
                limit=top_k,
                query_filter=q_filter,
            )

        results: List[Tuple[str, float, Dict[str, Any]]] = []
        for h in hits:
            pl = dict(h.payload or {})
            raw_id = str(pl.get("_raw_id", h.id))
            results.append((raw_id, float(h.score), pl))
        return results

    def count(self, collection: str) -> int:
        self.ensure_collection(collection)
        return int(self.client.count(collection_name=collection).count)
