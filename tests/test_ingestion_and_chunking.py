"""Tests for high-fidelity PDF/Markdown parsing and LangChain semantic hierarchical chunking."""

from pathlib import Path

from cognitiverag.ingestion import HighFidelityDocumentParser, SemanticHierarchicalChunker
from cognitiverag.llm import LocalSemanticEmbeddingProvider
from sample_docs.generate_sample_pdf import generate_sample_pdf


def test_pdf_parsing_preserves_structure_and_tables(tmp_path: Path) -> None:
    pdf_path = generate_sample_pdf(tmp_path / "guide.pdf")
    parser = HighFidelityDocumentParser(prefer_unstructured=True)
    parsed = parser.parse_file(pdf_path, title="CognitiveRAG Guide")

    assert parsed.page_count >= 1
    assert "Bionic Cognitive Memory" in parsed.markdown
    assert "Hybrid Retrieval" in parsed.markdown
    assert "|" in parsed.markdown  # Table extracted as Markdown table


def test_semantic_hierarchical_chunker_preserves_breadcrumbs() -> None:
    md = """# Systems Guide

## Chapter 1: Retrieval
BM25 scores exact lexical matches using inverse document frequency. Qdrant stores dense cosine vectors.

### 1.1 Reciprocal Rank Fusion
RRF fuses sparse and dense rankings without score calibration. Multi-Query Expansion widens recall across synonyms.

## Chapter 2: Memory
Episodic memory records timestamped turns in Neo4j and Qdrant for long-conversation traceability.
"""
    parser = HighFidelityDocumentParser()
    doc = parser.parse_markdown(md, title="Systems Guide")
    chunker = SemanticHierarchicalChunker(
        embedder=LocalSemanticEmbeddingProvider(),
        max_chars=260,
        min_chars=60,
    )
    chunks = chunker.chunk_document(doc)
    assert len(chunks) >= 3
    assert any("1.1 Reciprocal Rank Fusion" in " > ".join(c.heading_path) for c in chunks)
    assert all(c.contextualized_text.startswith("[Systems Guide |") for c in chunks)
