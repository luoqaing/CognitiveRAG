"""Multi-dimensional Cognitive Memory & High-Precision RAG Document Learning Agent."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, List, Optional

from cognitiverag.agent.langgraph_workflow import build_self_rag_graph
from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.ingestion import HighFidelityDocumentParser, SemanticHierarchicalChunker
from cognitiverag.llm import (
    EmbeddingProvider,
    LLMProvider,
    create_embedding_provider,
    create_llm_provider,
)
from cognitiverag.memory import BionicCognitiveMemory, KnowledgeGraphStore, QdrantVectorStore
from cognitiverag.memory.session_store import SessionMetricsStore
from cognitiverag.models import DocumentChunk, LearningReport, ParsedDocument, QAResponse
from cognitiverag.retrieval import HybridRetriever
from cognitiverag.retrieval.reranker import BaseReranker, CrossEncoderAPIReranker, PassthroughReranker


class CognitiveLearningAgent:
    """LangGraph Self-RAG document learning assistant with 3-tier bionic cognitive memory."""

    def __init__(
        self,
        config: Optional[CognitiveRAGConfig] = None,
        embedder: Optional[EmbeddingProvider] = None,
        llm: Optional[LLMProvider] = None,
        reranker: Optional[BaseReranker] = None,
        session_db_path: Optional[Path] = None,
    ) -> None:
        self.config = config or CognitiveRAGConfig()
        self.embedder = embedder or create_embedding_provider(self.config)
        self.llm = llm or create_llm_provider(self.config)

        self.parser = HighFidelityDocumentParser(prefer_unstructured=True)
        self.chunker = SemanticHierarchicalChunker(
            embedder=self.embedder,
            max_chars=self.config.chunk_max_chars,
            min_chars=self.config.chunk_min_chars,
            similarity_threshold=self.config.semantic_similarity_threshold,
        )
        self.vector_store = QdrantVectorStore(self.config, vector_dim=self.embedder.dim)
        self.graph_store = KnowledgeGraphStore(self.config)
        self.memory = BionicCognitiveMemory(
            config=self.config,
            embedder=self.embedder,
            vector_store=self.vector_store,
            graph_store=self.graph_store,
        )
        self.retriever = HybridRetriever(
            config=self.config,
            embedder=self.embedder,
            vector_store=self.vector_store,
            llm=self.llm,
        )
        api_reranker = CrossEncoderAPIReranker()
        self.reranker: BaseReranker = reranker or (api_reranker if api_reranker.endpoint_url else PassthroughReranker())
        self.session_store = SessionMetricsStore(db_path=session_db_path)
        self.documents: Dict[str, ParsedDocument] = {}
        self.self_rag_graph = build_self_rag_graph(self)

    def ingest_file(self, file_path: Path, title: Optional[str] = None) -> Dict[str, object]:
        parsed = self.parser.parse_file(file_path, title=title)
        return self._index_parsed_document(parsed)

    def ingest_markdown(self, markdown_text: str, title: str, source_path: str = "<inline>") -> Dict[str, object]:
        parsed = self.parser.parse_markdown(markdown_text, title=title, source_path=source_path)
        return self._index_parsed_document(parsed)

    def _index_parsed_document(self, parsed: ParsedDocument) -> Dict[str, object]:
        self.documents[parsed.doc_id] = parsed
        chunks: List[DocumentChunk] = self.chunker.chunk_document(parsed)
        self.retriever.index_chunks(chunks)

        concepts, relations = self.llm.extract_concepts_and_relations(
            parsed.markdown,
            doc_title=parsed.title,
        )
        self.memory.consolidate_semantic_knowledge(concepts, relations)

        return {
            "doc_id": parsed.doc_id,
            "title": parsed.title,
            "parser_backend": parsed.parser_backend,
            "page_count": parsed.page_count,
            "chunk_count": len(chunks),
            "concepts_extracted": len(concepts),
            "relations_extracted": len(relations),
        }

    def _contextualize_query(self, session_id: str, question: str) -> str:
        working = list(self.memory._session_working(session_id))
        if not working:
            return question
        follow_up_markers = ("it", "this", "that", "they", "them", "its", "above", "它", "这", "那", "上述", "继续", "详细")
        tokens = question.lower().split()
        is_short_followup = len(question) < 42 or any(m in tokens or m in question for m in follow_up_markers)
        if not is_short_followup:
            return question
        recent_concepts: List[str] = []
        for turn in reversed(working[-4:]):
            for c in turn.concepts:
                if c not in recent_concepts:
                    recent_concepts.append(c)
        if recent_concepts:
            return f"{question} (context: {', '.join(recent_concepts[:4])})"
        return question

    def ask(
        self,
        question: str,
        session_id: str = "default",
        top_k: Optional[int] = None,
        use_hybrid: bool = True,
    ) -> QAResponse:
        """Run the LangGraph Self-RAG / CRAG state machine and record telemetry."""
        t0 = time.perf_counter()
        final_state = self.self_rag_graph.invoke(
            {
                "session_id": session_id,
                "question": question,
                "top_k": top_k or self.config.top_k,
                "use_hybrid": use_hybrid,
                "workflow_trace": [],
            }
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Persist episode & telemetry to SQLite
        episodes = self.memory.get_session_episodes(session_id)
        if episodes:
            self.session_store.save_episode(episodes[-1])
        self.session_store.record_qa_metric(
            session_id=session_id,
            question=question,
            use_hybrid=use_hybrid,
            retrieved_count=len(final_state.get("retrieved_chunks", [])),
            faithfulness=float(final_state.get("faithfulness_score", 1.0)),
            latency_ms=latency_ms,
            workflow_trace=list(final_state.get("workflow_trace", [])),
        )

        return QAResponse(
            session_id=session_id,
            question=question,
            answer=str(final_state.get("answer", "")),
            expanded_queries=list(final_state.get("expanded_queries", [])),
            hyde_document=str(final_state.get("hyde_document", "")),
            retrieved_chunks=list(final_state.get("retrieved_chunks", [])),
            memory_used=final_state["memory_bundle"],
            extracted_concepts=list(final_state.get("extracted_concepts", [])),
            episode_id=str(final_state.get("episode_id", "")),
            workflow_trace=list(final_state.get("workflow_trace", [])),
            faithfulness_self_check=float(final_state.get("faithfulness_score", 1.0)),
        )

    def generate_learning_report(self, session_id: str = "default") -> LearningReport:
        """Synthesize a Markdown learning report with Ebbinghaus spaced-repetition review & self-quiz."""
        episodes = self.memory.get_session_episodes(session_id)
        timeline_nodes = self.graph_store.get_temporal_timeline(session_id)
        concepts = self.memory.get_concepts_with_retention(limit=20)
        due_review = self.memory.get_due_for_review(retention_threshold=0.80)
        relations = self.graph_store.list_relations(limit=20)
        doc_titles = [doc.title for doc in self.documents.values()]

        timeline_lines = [
            f"Episode #{ep.get('sequence_num')}: {ep.get('question')} ({ep.get('timestamp', '')[:19]})"
            for ep in timeline_nodes
        ]

        md: List[str] = [
            f"# CognitiveRAG Learning Report — Session `{session_id}`",
            "",
            "## 1. Study Overview",
            f"- **Documents Studied**: {', '.join(doc_titles) if doc_titles else 'None'}",
            f"- **Total Learning Episodes**: {len(episodes)}",
            f"- **Core Concepts Consolidated**: {len(concepts)}",
            f"- **Knowledge Graph Relations**: {len(relations)}",
            "",
            "## 2. Core Concepts, Mastery & Ebbinghaus Retention",
        ]
        if concepts:
            md.append("| Concept | Mentions | Mastery | Retention R(t) | Stability | Definition |")
            md.append("| --- | ---: | ---: | ---: | ---: | --- |")
            for c in concepts[:12]:
                defn = (c.definition or "Extracted from document study").replace("|", "/")[:95]
                md.append(
                    f"| **{c.name}** | {c.mention_count} | {int(c.mastery_level * 100)}% | "
                    f"{int(c.retention_score * 100)}% | {c.stability_hours:.0f}h | {defn} |"
                )
        else:
            md.append("_No concepts extracted yet._")

        md.append("")
        md.append("## 3. Knowledge Graph Relationships (Logical Reasoning Chains)")
        if relations:
            for r in relations[:12]:
                md.append(f"- `{r.source}` —**[{r.relation}]**→ `{r.target}`")
        else:
            md.append("_No relations recorded yet._")

        md.append("")
        md.append("## 4. Chronological Learning Journey (Temporal Trace)")
        if timeline_lines:
            for item in timeline_lines:
                md.append(f"- {item}")
        else:
            md.append("_No learning episodes recorded in this session._")

        md.append("")
        md.append("## 5. Ebbinghaus Spaced-Repetition Review & Self-Quiz")
        review_targets = (due_review or concepts)[:3]
        if review_targets:
            for idx, c in enumerate(review_targets, start=1):
                md.append(
                    f"- **Review #{idx} — {c.name}** (Retention `{int(c.retention_score * 100)}%`, Mastery `{int(c.mastery_level * 100)}%`): "
                    f"_Self-Quiz: Explain how `{c.name}` works and how it connects to related concepts in the document._"
                )
        else:
            md.append("- Upload additional technical PDFs to expand the semantic knowledge graph.")

        return LearningReport(
            session_id=session_id,
            total_episodes=len(episodes),
            documents_studied=doc_titles,
            core_concepts=concepts[:15],
            knowledge_relations=relations[:15],
            learning_timeline=timeline_lines,
            markdown_report="\n".join(md) + "\n",
        )
