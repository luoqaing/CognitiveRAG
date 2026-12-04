"""Core domain schemas for CognitiveRAG parsing, memory, retrieval, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ParsedSection(BaseModel):
    heading_path: List[str] = Field(default_factory=list)
    level: int = 1
    page_number: int = 1
    element_type: str = "NarrativeText"  # Title | NarrativeText | Table | ListItem | CodeSnippet
    content: str


class ParsedDocument(BaseModel):
    doc_id: str = Field(default_factory=lambda: f"doc_{uuid.uuid4().hex[:10]}")
    title: str
    source_path: str
    parser_backend: str  # unstructured | pymupdf4llm | pymupdf | markdown
    page_count: int = 1
    markdown: str
    sections: List[ParsedSection] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    parsed_at: str = Field(default_factory=utc_now_iso)


class DocumentChunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: f"chk_{uuid.uuid4().hex[:10]}")
    doc_id: str
    doc_title: str
    heading_path: List[str] = Field(default_factory=list)
    chunk_index: int = 0
    page_number: int = 1
    text: str
    contextualized_text: str = ""
    parent_id: Optional[str] = None
    parent_text: str = ""
    char_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    score: float
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    graph_boost: float = 0.0
    retrieval_sources: List[str] = Field(default_factory=list)


class WorkingTurn(BaseModel):
    turn_id: str = Field(default_factory=lambda: f"turn_{uuid.uuid4().hex[:8]}")
    role: str  # user | assistant
    content: str
    concepts: List[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


class EpisodicMemoryRecord(BaseModel):
    episode_id: str = Field(default_factory=lambda: f"ep_{uuid.uuid4().hex[:8]}")
    session_id: str
    sequence_num: int
    question: str
    answer_summary: str
    cited_doc_ids: List[str] = Field(default_factory=list)
    concepts: List[str] = Field(default_factory=list)
    mastery_signal: float = 0.7
    timestamp: str = Field(default_factory=utc_now_iso)


class ConceptNode(BaseModel):
    name: str
    definition: str = ""
    source_docs: List[str] = Field(default_factory=list)
    mention_count: int = 1
    mastery_level: float = 0.5
    stability_hours: float = 24.0
    retention_score: float = 1.0
    last_seen: str = Field(default_factory=utc_now_iso)


class ConceptRelation(BaseModel):
    source: str
    relation: str  # RELATES_TO | REQUIRES | PART_OF | COMPARED_WITH | MENTIONS
    target: str
    evidence: str = ""
    weight: float = 1.0


class MemoryContextBundle(BaseModel):
    working_turns: List[WorkingTurn] = Field(default_factory=list)
    episodic_matches: List[EpisodicMemoryRecord] = Field(default_factory=list)
    semantic_concepts: List[ConceptNode] = Field(default_factory=list)
    graph_reasoning_paths: List[str] = Field(default_factory=list)


class QAResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    expanded_queries: List[str] = Field(default_factory=list)
    hyde_document: str = ""
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    memory_used: MemoryContextBundle = Field(default_factory=MemoryContextBundle)
    extracted_concepts: List[str] = Field(default_factory=list)
    episode_id: str = ""
    workflow_trace: List[str] = Field(default_factory=list)
    faithfulness_self_check: float = 1.0


class LearningReport(BaseModel):
    session_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    total_episodes: int
    documents_studied: List[str] = Field(default_factory=list)
    core_concepts: List[ConceptNode] = Field(default_factory=list)
    knowledge_relations: List[ConceptRelation] = Field(default_factory=list)
    learning_timeline: List[str] = Field(default_factory=list)
    markdown_report: str


class RagasSampleResult(BaseModel):
    sample_id: str
    question: str
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    retrieved_ids: List[str] = Field(default_factory=list)


class RagasComparisonReport(BaseModel):
    dataset_size: int
    baseline_avg: Dict[str, float]
    optimized_avg: Dict[str, float]
    relative_improvement_pct: Dict[str, float]
    baseline_samples: List[RagasSampleResult] = Field(default_factory=list)
    optimized_samples: List[RagasSampleResult] = Field(default_factory=list)
