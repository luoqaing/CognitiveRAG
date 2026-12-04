"""Tests for BM25 + Qdrant Vector Hybrid Retrieval with RRF, MQE, and HyDE."""

from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.ingestion import HighFidelityDocumentParser, SemanticHierarchicalChunker
from cognitiverag.llm import LocalGroundedLLMProvider, LocalSemanticEmbeddingProvider
from cognitiverag.memory import QdrantVectorStore
from cognitiverag.retrieval import HybridRetriever


def test_hybrid_retriever_fuses_bm25_and_vector_with_mqe_and_hyde() -> None:
    cfg = CognitiveRAGConfig(top_k=3)
    emb = LocalSemanticEmbeddingProvider(dim=cfg.embedding_dim)
    vs = QdrantVectorStore(cfg, vector_dim=emb.dim)
    llm = LocalGroundedLLMProvider()
    retriever = HybridRetriever(cfg, emb, vs, llm)

    md = """# RAG Deep Dive

## BM25 Sparse Retrieval
BM25 matches exact identifiers such as `ERR_TOKEN_429` and parameter `rrf_k=60`.

## Vector Search in Qdrant
Qdrant performs HNSW approximate nearest neighbor cosine similarity for semantic paraphrasing.

## Hallucination Control
Grounded citation synthesis and Ragas Faithfulness scoring ensure answers remain faithful to evidence.
"""
    doc = HighFidelityDocumentParser().parse_markdown(md, title="RAG Deep Dive")
    chunks = SemanticHierarchicalChunker(emb).chunk_document(doc)
    retriever.index_chunks(chunks)

    hits, bundle = retriever.retrieve_hybrid("What does rrf_k=60 and ERR_TOKEN_429 relate to?", top_k=3)
    assert len(bundle.expanded_queries) >= 2
    assert len(bundle.hyde_document) > 20
    assert len(hits) >= 1
    assert "ERR_TOKEN_429" in hits[0].chunk.text
    assert any(src.startswith("bm25") for src in hits[0].retrieval_sources)
