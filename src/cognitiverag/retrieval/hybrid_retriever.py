"""Dual-path Hybrid Retriever: BM25 + Qdrant Dense Vector + RRF + MQE + HyDE + Rerank."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.llm.embeddings import EmbeddingProvider, tokenize_bilingual
from cognitiverag.llm.provider import LLMProvider
from cognitiverag.memory.vector_store import QdrantVectorStore
from cognitiverag.models import DocumentChunk, RetrievedChunk
from cognitiverag.retrieval.bm25 import BM25Retriever
from cognitiverag.retrieval.query_expansion import EnhancedQueryBundle, QueryEnhancer

CHUNK_COLLECTION = "document_chunks"


class HybridRetriever:
    """Combines BM25 sparse retrieval with Qdrant dense retrieval via Reciprocal Rank Fusion."""

    def __init__(
        self,
        config: CognitiveRAGConfig,
        embedder: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        llm: LLMProvider,
        collection_name: str = CHUNK_COLLECTION,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.vectors = vector_store
        self.collection_name = collection_name
        self.bm25 = BM25Retriever()
        self.enhancer = QueryEnhancer(llm)
        self._chunk_store: Dict[str, DocumentChunk] = {}

    def index_chunks(self, chunks: List[DocumentChunk]) -> int:
        if not chunks:
            return 0
        texts = [ch.contextualized_text or ch.text for ch in chunks]
        vectors = self.embedder.embed_texts(texts)
        ids = [ch.chunk_id for ch in chunks]
        payloads = [ch.model_dump() for ch in chunks]

        self.vectors.upsert(self.collection_name, ids, vectors, payloads)
        self.bm25.add_chunks(chunks)
        for ch in chunks:
            self._chunk_store[ch.chunk_id] = ch
        return len(chunks)

    def retrieve_vector_only(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Baseline single-query pure dense vector retrieval (for Ragas baseline evaluation)."""
        q_vec = self.embedder.embed_query(query)
        hits = self.vectors.search(self.collection_name, query_vector=q_vec, top_k=top_k)
        results: List[RetrievedChunk] = []
        for rank, (cid, score, payload) in enumerate(hits, start=1):
            chunk = self._resolve_chunk(cid, payload)
            if chunk is not None:
                results.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=round(score, 5),
                        vector_rank=rank,
                        retrieval_sources=["vector"],
                    )
                )
        return results

    def retrieve_hybrid(
        self,
        query: str,
        top_k: Optional[int] = None,
        enable_multi_query: bool = True,
        enable_hyde: bool = True,
        boost_concepts: Optional[List[str]] = None,
    ) -> Tuple[List[RetrievedChunk], EnhancedQueryBundle]:
        """Optimized dual-path BM25 + Qdrant Dense + MQE + HyDE + RRF + precision reranking."""
        k = top_k or self.config.top_k
        candidate_k = max(k * 3, 12)
        bundle = self.enhancer.enhance(
            query,
            enable_multi_query=enable_multi_query,
            enable_hyde=enable_hyde,
            num_queries=3,
        )

        rrf_scores: Dict[str, float] = {}
        bm25_best_rank: Dict[str, int] = {}
        bm25_orig_scores: Dict[str, float] = {}
        vec_best_rank: Dict[str, int] = {}
        vec_orig_scores: Dict[str, float] = {}
        sources_map: Dict[str, Set[str]] = {}
        rrf_k = self.config.rrf_k

        # 1. BM25 Sparse Path across original + expanded queries
        for q_idx, q_text in enumerate(bundle.expanded_queries):
            q_weight = self.config.bm25_weight * (1.0 if q_idx == 0 else 0.45)
            for rank, (chunk, raw_score) in enumerate(self.bm25.search(q_text, top_k=candidate_k), start=1):
                cid = chunk.chunk_id
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + q_weight / (rrf_k + rank)
                bm25_best_rank[cid] = min(bm25_best_rank.get(cid, 999), rank)
                if q_idx == 0:
                    bm25_orig_scores[cid] = raw_score
                sources_map.setdefault(cid, set()).add("bm25" if q_idx == 0 else "bm25_mqe")

        # 2. Qdrant Dense Vector Path across original + expanded queries
        for q_idx, q_text in enumerate(bundle.expanded_queries):
            q_weight = self.config.vector_weight * (1.0 if q_idx == 0 else 0.45)
            q_vec = self.embedder.embed_query(q_text)
            for rank, (cid, sim, payload) in enumerate(
                self.vectors.search(self.collection_name, query_vector=q_vec, top_k=candidate_k),
                start=1,
            ):
                self._resolve_chunk(cid, payload)
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + q_weight / (rrf_k + rank)
                vec_best_rank[cid] = min(vec_best_rank.get(cid, 999), rank)
                if q_idx == 0:
                    vec_orig_scores[cid] = max(0.0, sim)
                sources_map.setdefault(cid, set()).add("vector" if q_idx == 0 else "vector_mqe")

        # 3. HyDE Dense Vector Path
        if bundle.hyde_document:
            hyde_vec = self.embedder.embed_query(bundle.hyde_document)
            hyde_weight = self.config.vector_weight * 0.55
            for rank, (cid, _sim, payload) in enumerate(
                self.vectors.search(self.collection_name, query_vector=hyde_vec, top_k=candidate_k),
                start=1,
            ):
                self._resolve_chunk(cid, payload)
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + hyde_weight / (rrf_k + rank)
                vec_best_rank[cid] = min(vec_best_rank.get(cid, 999), rank)
                sources_map.setdefault(cid, set()).add("hyde")

        # 4. IDF-weighted BM25 + Dense + Heading + Dual-Agreement precision reranking
        max_bm25 = max(bm25_orig_scores.values(), default=1.0) or 1.0
        max_vec = max(vec_orig_scores.values(), default=1.0) or 1.0
        q_terms = set(tokenize_bilingual(query, drop_stopwords=True))
        concept_terms = {c.lower() for c in (boost_concepts or []) if c.lower() in query.lower()}

        scored: List[RetrievedChunk] = []
        for cid, base_rrf in rrf_scores.items():
            chunk = self._chunk_store.get(cid)
            if chunk is None:
                continue

            heading_terms = set(tokenize_bilingual(" ".join(chunk.heading_path), drop_stopwords=True))
            heading_cov = len(q_terms & heading_terms) / max(1, len(q_terms))
            bm25_norm = bm25_orig_scores.get(cid, 0.0) / max_bm25
            vec_norm = vec_orig_scores.get(cid, 0.0) / max_vec
            dual_agreement = 1.0 if (cid in bm25_best_rank and cid in vec_best_rank) else 0.0

            g_boost = 0.0
            if concept_terms:
                lower_body = chunk.text.lower()
                hits = sum(1 for c in concept_terms if c in lower_body)
                g_boost = min(0.004, hits * 0.0015)

            final_score = (
                base_rrf
                + 0.030 * bm25_norm
                + 0.014 * vec_norm
                + 0.018 * heading_cov
                + 0.008 * dual_agreement
                + g_boost
            )
            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(final_score, 6),
                    bm25_rank=bm25_best_rank.get(cid),
                    vector_rank=vec_best_rank.get(cid),
                    graph_boost=round(g_boost, 5),
                    retrieval_sources=sorted(sources_map.get(cid, set())),
                )
            )

        scored.sort(key=lambda r: -r.score)
        if not scored:
            return [], bundle

        # Adaptive score-margin pruning: drop noisy tail chunks far below top-1 score
        top_score = scored[0].score
        filtered = [scored[0]]
        for cand in scored[1:k]:
            if cand.score >= top_score * 0.65:
                filtered.append(cand)
        return filtered, bundle

    def _resolve_chunk(self, chunk_id: str, payload: Dict) -> Optional[DocumentChunk]:
        if chunk_id in self._chunk_store:
            return self._chunk_store[chunk_id]
        cleaned = {k: v for k, v in payload.items() if not k.startswith("_")}
        if cleaned:
            ch = DocumentChunk.model_validate(cleaned)
            self._chunk_store[chunk_id] = ch
            return ch
        return None
