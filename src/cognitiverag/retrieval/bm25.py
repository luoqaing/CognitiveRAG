"""Bilingual BM25 lexical retriever over hierarchical document chunks."""

from __future__ import annotations

from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

from cognitiverag.llm.embeddings import tokenize_bilingual
from cognitiverag.models import DocumentChunk


class BM25Retriever:
    """In-memory BM25Okapi index supporting incremental chunk additions."""

    def __init__(self) -> None:
        self._chunks: List[DocumentChunk] = []
        self._chunk_by_id: Dict[str, DocumentChunk] = {}
        self._tokenized_corpus: List[List[str]] = []
        self._bm25: BM25Okapi | None = None

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        for ch in chunks:
            if ch.chunk_id in self._chunk_by_id:
                continue
            self._chunks.append(ch)
            self._chunk_by_id[ch.chunk_id] = ch
            # Weight headings slightly higher in lexical matching by repeating breadcrumb
            heading_boost = " ".join(ch.heading_path)
            tokens = tokenize_bilingual(f"{heading_boost} {heading_boost} {ch.text}", drop_stopwords=True)
            self._tokenized_corpus.append(tokens or ["_empty_"])
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)

    def search(self, query: str, top_k: int = 8) -> List[Tuple[DocumentChunk, float]]:
        if self._bm25 is None or not self._chunks:
            return []
        q_tokens = tokenize_bilingual(query, drop_stopwords=True)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: -float(scores[i]))[:top_k]
        results: List[Tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            sc = float(scores[idx])
            if sc > 0.0:
                results.append((self._chunks[idx], sc))
        return results

    def get_chunk(self, chunk_id: str) -> DocumentChunk | None:
        return self._chunk_by_id.get(chunk_id)

    def all_chunks(self) -> List[DocumentChunk]:
        return list(self._chunks)
