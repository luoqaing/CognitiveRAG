"""Pluggable Reranker abstraction: HTTP Cross-Encoder API (BGE/Jina/Cohere) + Local reranker."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import List, Optional

import httpx

from cognitiverag.models import RetrievedChunk


class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int) -> List[RetrievedChunk]:
        raise NotImplementedError


class CrossEncoderAPIReranker(BaseReranker):
    """Calls a Cohere/Jina/BGE-compatible HTTP `/rerank` endpoint with graceful fallback."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "bge-reranker-v2-m3",
        timeout_sec: float = 10.0,
    ) -> None:
        self.endpoint_url = endpoint_url or os.getenv("COGRAG_RERANK_URL", "")
        self.api_key = api_key or os.getenv("COGRAG_RERANK_API_KEY", "")
        self.model = model
        self.timeout_sec = timeout_sec

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int) -> List[RetrievedChunk]:
        if not candidates or not self.endpoint_url:
            return candidates[:top_k]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [c.chunk.contextualized_text or c.chunk.text for c in candidates],
            "top_n": min(top_k, len(candidates)),
        }
        try:
            resp = httpx.post(self.endpoint_url, json=payload, headers=headers, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            reranked: List[RetrievedChunk] = []
            for item in data.get("results", []):
                idx = int(item["index"])
                sc = float(item.get("relevance_score", candidates[idx].score))
                rc = candidates[idx].model_copy(deep=True)
                rc.score = round(sc, 6)
                if "cross_encoder" not in rc.retrieval_sources:
                    rc.retrieval_sources.append("cross_encoder")
                reranked.append(rc)
            return reranked[:top_k] if reranked else candidates[:top_k]
        except Exception:
            return candidates[:top_k]


class PassthroughReranker(BaseReranker):
    """Uses the hybrid retriever's IDF-weighted RRF + heading scores directly."""

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_k: int) -> List[RetrievedChunk]:
        return candidates[:top_k]
