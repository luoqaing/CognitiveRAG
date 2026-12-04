"""Built-in multi-document QA benchmark comparing Baseline Vector RAG vs Optimized CognitiveRAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.evaluation.ragas_eval import EvalSample, RagasEvaluator
from cognitiverag.models import DocumentChunk, RagasComparisonReport

BENCHMARK_CORPUS_MD = """# Distributed AI & Modern RAG Systems Handbook

## 1. Document Parsing & Layout Preservation
### 1.1 Limitations of Traditional PDF Extraction
Traditional PDF parsers such as basic text stream extractors flatten multi-column layouts, strip section hierarchy, and corrupt Markdown tables into unreadable token sequences. Without structural boundaries, downstream retrieval splits tables in half and mixes unrelated footnotes into body paragraphs.

### 1.2 Unstructured High-Fidelity Layout Recognition
Unstructured replaces naive text extraction with layout-aware element classification covering Title, NarrativeText, ListItem, and Table elements. Converting parsed elements into clean hierarchical Markdown preserves heading levels and tabular alignment, improving downstream chunk coherence.

## 2. Semantic-Aware Hierarchical Chunking
### 2.1 Fixed-Size Character Windows vs Semantic Boundaries
Fixed-size sliding windows cut sentences mid-thought and separate code or metric definitions from their parent section headings. When a retriever fetches an orphaned snippet, the LLM lacks heading context and suffers from lower context precision.

### 2.2 LangChain Markdown Header & Semantic Boundary Splitting
Combining LangChain MarkdownHeaderTextSplitter with adjacent-sentence cosine similarity splitting creates atomic chunks aligned with topic transitions. Prepending breadcrumb paths such as `[Doc | Section > Subsection]` ensures every indexed chunk retains full hierarchical context.

## 3. Dual-Path Hybrid Retrieval & Query Enhancement
### 3.1 Sparse BM25 Lexical Matching
BM25 excels on exact acronyms, error codes, hyperparameter identifiers like `rrf_k=60`, and rare technical names where dense embeddings often smooth over exact token matches.

### 3.2 Dense Vector Search in Qdrant
Qdrant stores L2-normalized dense embeddings with HNSW approximate nearest neighbor indexing and payload filtering. Dense retrieval bridges lexical gaps by matching conceptual paraphrases even when exact keywords differ.

### 3.3 Reciprocal Rank Fusion (RRF), Multi-Query Expansion, and HyDE
Reciprocal Rank Fusion combines BM25 and Qdrant rankings via `score = sum(w / (k + rank))`, eliminating scale calibration issues between lexical and cosine scores. Multi-Query Expansion generates diverse query reformulations while Hypothetical Document Embeddings (HyDE) synthesize an answer-shaped passage to align query vectors with document space.

## 4. Multi-Dimensional Bionic Cognitive Memory
### 4.1 Working Memory Buffer
Working Memory maintains a bounded short-term sliding window of active dialogue turns and active concepts to resolve immediate follow-up references like pronouns without overflowing the LLM context window.

### 4.2 Episodic Memory & Temporal Traceability
Episodic Memory logs each Q&A interaction with timestamps and links consecutive turns via `[:NEXT_EPISODE]` edges in Neo4j while indexing summaries in Qdrant. This dual index enables both chronological learning-journey reconstruction and semantic recall of earlier study sessions.

### 4.3 Semantic Memory & Neo4j Logical Reasoning
Semantic Memory consolidates extracted core concepts, definitions, and typed edges such as `[:REQUIRES]`, `[:PART_OF]`, and `[:COMPARED_WITH]` inside Neo4j. Multi-hop graph traversal uncovers prerequisite relationships across multiple documents and generates structured learning reports.

## 5. Hallucination Suppression & Ragas Evaluation
### 5.1 Grounded Citation Synthesis
Strict citation-grounded synthesis forces every generated claim to trace back to retrieved document sections, significantly suppressing unsupported extrapolations and model hallucinations.

### 5.2 Ragas Evaluation Metrics
Ragas evaluates RAG pipelines across four quantitative dimensions: Context Precision measures whether relevant chunks rank at the top, Context Recall checks ground-truth fact coverage, Faithfulness verifies answer grounding against retrieved passages, and Answer Relevancy measures direct alignment with the user question.

## 6. Production Operations & Related Infrastructure Notes
### 6.1 PDF Storage & Object Lifecycle
Raw uploaded PDF documents can be archived in S3-compatible object storage with lifecycle policies transitioning inactive documents to cold archive tiers after 90 days. Metadata indexes track upload timestamps, SHA-256 checksums, and tenant ownership without altering retrieval scoring logic.

### 6.2 Vector Index Hardware Sizing & Sharding
At cluster scale, Qdrant deployment sizing considers RAM-to-vector ratios, mmap disk spilling, scalar quantization, and shard replication factors across availability zones for high availability during rolling upgrades.

### 6.3 Graph Backup & Monitoring Dashboards
Production graph deployments export scheduled Cypher snapshots, track query latency percentiles (p95/p99), and alert on bolt connection pool saturation or excessive transaction memory usage.

### 6.4 Prompt Caching & API Rate Budgets
Gateway middleware enforces per-tenant token rate budgets, exponential retry backoff on HTTP 429 responses, and prompt prefix caching for static system instructions to reduce inference latency and token billing.
"""


def build_benchmark_samples() -> List[EvalSample]:
    return [
        EvalSample(
            sample_id="Q01",
            question="How does Unstructured improve PDF parsing over traditional text extractors?",
            ground_truth="Unstructured classifies Title, NarrativeText, ListItem, and Table elements into clean hierarchical Markdown, preserving heading levels and tabular alignment.",
            expected_keywords=["Unstructured", "Title", "Table", "Markdown", "heading"],
            expected_heading_hint="1.2 Unstructured",
        ),
        EvalSample(
            sample_id="Q02",
            question="Why does LangChain MarkdownHeaderTextSplitter plus semantic splitting preserve document logic?",
            ground_truth="It splits at heading hierarchy and semantic topic transitions while prepending breadcrumb paths so every chunk retains hierarchical context.",
            expected_keywords=["MarkdownHeaderTextSplitter", "cosine", "breadcrumb", "hierarchical"],
            expected_heading_hint="2.2 LangChain",
        ),
        EvalSample(
            sample_id="Q03",
            question="When does BM25 outperform dense embeddings in technical RAG retrieval?",
            ground_truth="BM25 excels on exact acronyms, error codes, hyperparameter identifiers like rrf_k=60, and rare technical names.",
            expected_keywords=["BM25", "acronyms", "rrf_k=60", "exact"],
            expected_heading_hint="3.1 Sparse BM25",
        ),
        EvalSample(
            sample_id="Q04",
            question="How do RRF, Multi-Query Expansion, and HyDE work together to boost recall?",
            ground_truth="Reciprocal Rank Fusion combines BM25 and Qdrant ranks via sum(w/(k+rank)), Multi-Query Expansion creates diverse reformulations, and HyDE synthesizes an answer-shaped passage.",
            expected_keywords=["Reciprocal Rank Fusion", "Multi-Query", "HyDE", "Qdrant"],
            expected_heading_hint="3.3 Reciprocal",
        ),
        EvalSample(
            sample_id="Q05",
            question="How does Episodic Memory achieve both temporal traceability and semantic recall?",
            ground_truth="Episodic Memory links consecutive turns via NEXT_EPISODE edges in Neo4j for chronological tracing while indexing summaries in Qdrant for semantic recall.",
            expected_keywords=["Episodic", "NEXT_EPISODE", "Neo4j", "Qdrant", "chronological"],
            expected_heading_hint="4.2 Episodic",
        ),
        EvalSample(
            sample_id="Q06",
            question="What typed relationships does Semantic Memory store in Neo4j for logical reasoning?",
            ground_truth="Semantic Memory stores REQUIRES, PART_OF, and COMPARED_WITH edges in Neo4j to support multi-hop prerequisite traversal and learning reports.",
            expected_keywords=["Semantic Memory", "REQUIRES", "PART_OF", "COMPARED_WITH", "Neo4j"],
            expected_heading_hint="4.3 Semantic",
        ),
        EvalSample(
            sample_id="Q07",
            question="What four metrics does Ragas use to evaluate RAG quality and hallucination suppression?",
            ground_truth="Ragas measures Context Precision, Context Recall, Faithfulness, and Answer Relevancy.",
            expected_keywords=["Ragas", "Context Precision", "Context Recall", "Faithfulness", "Answer Relevancy"],
            expected_heading_hint="5.2 Ragas",
        ),
        EvalSample(
            sample_id="Q08",
            question="What role does Qdrant play in dense vector search?",
            ground_truth="Qdrant stores L2-normalized dense embeddings with HNSW approximate nearest neighbor indexing and payload filtering to match conceptual paraphrases.",
            expected_keywords=["Qdrant", "HNSW", "payload", "dense", "paraphrases"],
            expected_heading_hint="3.2 Dense Vector",
        ),
    ]


def _naive_fixed_chunks(raw_text: str, doc_id: str, doc_title: str, window: int = 340) -> List[DocumentChunk]:
    """Simulates a traditional baseline: strips headings and slices blindly by fixed character window."""
    flattened = " ".join(
        ln.lstrip("# ").strip() for ln in raw_text.splitlines() if ln.strip()
    )
    chunks: List[DocumentChunk] = []
    idx = 0
    for start in range(0, len(flattened), window):
        piece = flattened[start : start + window].strip()
        if piece:
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    doc_title=doc_title,
                    heading_path=["FlatBody"],
                    chunk_index=idx,
                    text=piece,
                    contextualized_text=piece,
                    char_count=len(piece),
                )
            )
            idx += 1
    return chunks


def run_ragas_comparison(save_path: Path | None = None) -> RagasComparisonReport:
    """Compare Baseline (fixed-window + single-query dense vector) vs Optimized CognitiveRAG."""
    from cognitiverag.agent import CognitiveLearningAgent

    samples = build_benchmark_samples()

    # 1. Baseline Pipeline (naive flat fixed-size chunks + vector-only retrieval)
    base_agent = CognitiveLearningAgent(config=CognitiveRAGConfig(top_k=4))
    naive_chunks = _naive_fixed_chunks(
        BENCHMARK_CORPUS_MD,
        doc_id="doc_baseline",
        doc_title="Distributed AI Handbook",
        window=340,
    )
    base_agent.retriever.index_chunks(naive_chunks)

    # 2. Optimized Pipeline (structure-preserving Markdown + LangChain semantic chunking + Hybrid BM25+Vector+RRF+MQE+HyDE)
    opt_agent = CognitiveLearningAgent(config=CognitiveRAGConfig(top_k=4))
    opt_agent.ingest_markdown(BENCHMARK_CORPUS_MD, title="Distributed AI Handbook")

    evaluator = RagasEvaluator(embedder=opt_agent.embedder)
    base_results = []
    opt_results = []

    for s in samples:
        b_resp = base_agent.ask(s.question, session_id=f"eval_base_{s.sample_id}", top_k=4, use_hybrid=False)
        o_resp = opt_agent.ask(s.question, session_id=f"eval_opt_{s.sample_id}", top_k=4, use_hybrid=True)
        base_results.append(evaluator.evaluate_sample(s, b_resp.retrieved_chunks, b_resp.answer))
        opt_results.append(evaluator.evaluate_sample(s, o_resp.retrieved_chunks, o_resp.answer))

    report = evaluator.aggregate(base_results, opt_results)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    out = Path(__file__).resolve().parents[3] / "ragas_benchmark_results.json"
    report = run_ragas_comparison(save_path=out)
    print("=== CognitiveRAG Ragas Evaluation Comparison ===")
    print(f"Dataset Size: {report.dataset_size} QA pairs")
    for metric in ("context_precision", "context_recall", "faithfulness", "answer_relevancy"):
        b = report.baseline_avg[metric]
        o = report.optimized_avg[metric]
        imp = report.relative_improvement_pct[metric]
        print(f"  {metric:20s}: Baseline={b:.4f} -> Optimized={o:.4f} ({imp:+.2f}%)")
    print(f"Saved report to: {out}")


if __name__ == "__main__":
    main()
