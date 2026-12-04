"""Tests for 3-tier Bionic Cognitive Memory (Working, Episodic, Semantic) across Qdrant + Graph."""

from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.llm import LocalSemanticEmbeddingProvider
from cognitiverag.memory import BionicCognitiveMemory, KnowledgeGraphStore, QdrantVectorStore
from cognitiverag.models import ConceptNode, ConceptRelation


def test_bionic_memory_working_episodic_semantic_and_reasoning() -> None:
    cfg = CognitiveRAGConfig(working_memory_capacity=4)
    emb = LocalSemanticEmbeddingProvider(dim=cfg.embedding_dim)
    vs = QdrantVectorStore(cfg, vector_dim=emb.dim)
    gs = KnowledgeGraphStore(cfg)
    mem = BionicCognitiveMemory(cfg, emb, vs, gs)

    # Consolidate semantic concepts & relations
    mem.consolidate_semantic_knowledge(
        concepts=[
            ConceptNode(name="HybridRetrieval", definition="Combines BM25 and Qdrant vector search via RRF"),
            ConceptNode(name="Qdrant", definition="High-performance HNSW vector search engine"),
            ConceptNode(name="Neo4j", definition="Property graph database for temporal and logical reasoning"),
        ],
        relations=[
            ConceptRelation(source="HybridRetrieval", relation="REQUIRES", target="Qdrant"),
            ConceptRelation(source="Qdrant", relation="RELATES_TO", target="Neo4j"),
        ],
    )

    # Simulate long conversation exceeding working memory window (6 turns > capacity 4)
    for idx in range(1, 5):
        mem.add_working_turn("s1", "user", f"Question {idx} about Qdrant and HybridRetrieval", ["Qdrant", "HybridRetrieval"])
        mem.record_episode(
            session_id="s1",
            question=f"How does Qdrant support HybridRetrieval in step {idx}?",
            answer_summary="Qdrant provides dense HNSW retrieval fused with BM25 via RRF.",
            cited_doc_ids=["doc1"],
            concepts=["Qdrant", "HybridRetrieval"],
        )

    # Recall even after working memory evicted earlier turns -> Episodic & Semantic preserve context!
    bundle = mem.recall_context("s1", "Explain HybridRetrieval and its relation to Qdrant and Neo4j")
    assert len(bundle.working_turns) == 4
    assert len(bundle.episodic_matches) >= 1
    assert len(bundle.semantic_concepts) >= 1
    assert any("HybridRetrieval -[REQUIRES]-> Qdrant" in p for p in bundle.graph_reasoning_paths)

    timeline = gs.get_temporal_timeline("s1")
    assert [t["sequence_num"] for t in timeline] == [1, 2, 3, 4]
