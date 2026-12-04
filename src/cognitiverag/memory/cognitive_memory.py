"""Three-tier bionic cognitive memory: Working, Episodic, and Semantic consolidation."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import math
from typing import Deque, Dict, List, Optional

from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.llm.embeddings import EmbeddingProvider
from cognitiverag.memory.graph_store import KnowledgeGraphStore
from cognitiverag.memory.vector_store import QdrantVectorStore
from cognitiverag.models import (
    ConceptNode,
    ConceptRelation,
    EpisodicMemoryRecord,
    MemoryContextBundle,
    WorkingTurn,
)

EPISODIC_COLLECTION = "episodic_memory"
SEMANTIC_COLLECTION = "semantic_concepts"


def compute_ebbinghaus_retention(
    last_seen_iso: str,
    mention_count: int = 1,
    base_stability_hours: float = 24.0,
    now_utc: Optional[datetime] = None,
) -> tuple[float, float]:
    """Compute memory stability S (hours) and Ebbinghaus retention R(t) = exp(-dt / S)."""
    stability = base_stability_hours * (1.0 + 0.85 * math.log1p(max(0, mention_count - 1)))
    now = now_utc or datetime.now(timezone.utc)
    try:
        seen = datetime.fromisoformat(last_seen_iso)
        if seen.tzinfo is None:
            seen = seen.replace(tzinfo=timezone.utc)
        elapsed_hours = max(0.0, (now - seen).total_seconds() / 3600.0)
    except Exception:
        elapsed_hours = 0.0
    retention = math.exp(-elapsed_hours / max(1.0, stability))
    return round(stability, 2), round(retention, 4)


class BionicCognitiveMemory:
    """Bionic cognitive memory combining Qdrant semantic recall + Neo4j/Graph temporal reasoning."""

    def __init__(
        self,
        config: CognitiveRAGConfig,
        embedder: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        graph_store: KnowledgeGraphStore,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.vectors = vector_store
        self.graph = graph_store

        self._working: Dict[str, Deque[WorkingTurn]] = {}
        self._episodes: Dict[str, List[EpisodicMemoryRecord]] = {}

    def _session_working(self, session_id: str) -> Deque[WorkingTurn]:
        if session_id not in self._working:
            self._working[session_id] = deque(maxlen=self.config.working_memory_capacity)
        return self._working[session_id]

    def add_working_turn(self, session_id: str, role: str, content: str, concepts: Optional[List[str]] = None) -> WorkingTurn:
        turn = WorkingTurn(role=role, content=content, concepts=concepts or [])
        self._session_working(session_id).append(turn)
        return turn

    def consolidate_semantic_knowledge(
        self,
        concepts: List[ConceptNode],
        relations: List[ConceptRelation],
    ) -> None:
        """Persist distilled concepts into both Neo4j knowledge graph and Qdrant semantic index."""
        if concepts:
            texts = [f"{c.name}: {c.definition}" if c.definition else c.name for c in concepts]
            embs = self.embedder.embed_texts(texts)
            ids = [f"concept:{c.name.lower()}" for c in concepts]
            payloads = [c.model_dump() for c in concepts]
            self.vectors.upsert(SEMANTIC_COLLECTION, ids, embs, payloads)
            for c in concepts:
                self.graph.upsert_concept(c)
        for rel in relations:
            self.graph.upsert_relation(rel)

    def record_episode(
        self,
        session_id: str,
        question: str,
        answer_summary: str,
        cited_doc_ids: List[str],
        concepts: List[str],
    ) -> EpisodicMemoryRecord:
        """Store an episodic learning event across Qdrant (semantic recall) and Graph (temporal chain)."""
        sess_eps = self._episodes.setdefault(session_id, [])
        prev_id = sess_eps[-1].episode_id if sess_eps else None
        ep = EpisodicMemoryRecord(
            session_id=session_id,
            sequence_num=len(sess_eps) + 1,
            question=question,
            answer_summary=answer_summary[:320],
            cited_doc_ids=list(dict.fromkeys(cited_doc_ids)),
            concepts=list(dict.fromkeys(concepts)),
        )
        sess_eps.append(ep)

        # Index into Qdrant episodic collection
        ep_text = f"Q: {ep.question}\nA: {ep.answer_summary}\nConcepts: {', '.join(ep.concepts)}"
        vec = self.embedder.embed_query(ep_text)
        self.vectors.upsert(
            EPISODIC_COLLECTION,
            ids=[ep.episode_id],
            vectors=[vec],
            payloads=[ep.model_dump()],
        )

        # Link chronologically in Knowledge Graph (:Episode)-[:NEXT_EPISODE]->(:Episode)
        self.graph.record_episode_node(ep, previous_episode_id=prev_id)
        return ep

    def recall_context(
        self,
        session_id: str,
        query: str,
        top_k_episodes: int = 3,
        top_k_concepts: int = 5,
    ) -> MemoryContextBundle:
        """Recall multi-tier cognitive context for a query without long-conversation forgetting."""
        working_turns = list(self._session_working(session_id))
        q_vec = self.embedder.embed_query(query)

        # 1. Semantic recall from Episodic Memory in Qdrant
        ep_hits = self.vectors.search(
            EPISODIC_COLLECTION,
            query_vector=q_vec,
            top_k=top_k_episodes,
            filters={"session_id": session_id},
        )
        episodic_matches: List[EpisodicMemoryRecord] = []
        for _, score, pl in ep_hits:
            if score >= 0.15:
                cleaned = {k: v for k, v in pl.items() if not k.startswith("_")}
                episodic_matches.append(EpisodicMemoryRecord.model_validate(cleaned))

        # 2. Semantic Memory concepts from Qdrant
        sem_hits = self.vectors.search(
            SEMANTIC_COLLECTION,
            query_vector=q_vec,
            top_k=top_k_concepts,
        )
        semantic_concepts: List[ConceptNode] = []
        for _, score, pl in sem_hits:
            if score >= 0.12:
                cleaned = {k: v for k, v in pl.items() if not k.startswith("_")}
                semantic_concepts.append(ConceptNode.model_validate(cleaned))

        # 3. Logical multi-hop reasoning paths from Neo4j/Graph
        seed_names = [c.name for c in semantic_concepts]
        for ep in episodic_matches:
            for c in ep.concepts:
                if c not in seed_names:
                    seed_names.append(c)
        reasoning_paths = self.graph.get_reasoning_paths(seed_names[:6], max_hops=2, limit=6)

        return MemoryContextBundle(
            working_turns=working_turns,
            episodic_matches=episodic_matches,
            semantic_concepts=semantic_concepts,
            graph_reasoning_paths=reasoning_paths,
        )

    def get_session_episodes(self, session_id: str) -> List[EpisodicMemoryRecord]:
        return list(self._episodes.get(session_id, []))

    def get_concepts_with_retention(
        self,
        limit: int = 25,
        now_utc: Optional[datetime] = None,
    ) -> List[ConceptNode]:
        """Return consolidated concepts annotated with live Ebbinghaus retention scores."""
        concepts = self.graph.list_concepts(limit=limit)
        enriched: List[ConceptNode] = []
        for c in concepts:
            stability, retention = compute_ebbinghaus_retention(
                c.last_seen,
                mention_count=c.mention_count,
                base_stability_hours=c.stability_hours or 24.0,
                now_utc=now_utc,
            )
            c.stability_hours = stability
            c.retention_score = retention
            enriched.append(c)
        return enriched

    def get_due_for_review(
        self,
        retention_threshold: float = 0.75,
        now_utc: Optional[datetime] = None,
    ) -> List[ConceptNode]:
        """Identify concepts whose Ebbinghaus retention has decayed below threshold."""
        concepts = self.get_concepts_with_retention(limit=50, now_utc=now_utc)
        due = [c for c in concepts if c.retention_score < retention_threshold or c.mastery_level < 0.6]
        due.sort(key=lambda c: (c.retention_score, c.mastery_level))
        return due

    def inspect_memory(self, session_id: str) -> Dict[str, object]:
        return {
            "session_id": session_id,
            "working_turns": [t.model_dump() for t in self._session_working(session_id)],
            "episodic_count": len(self._episodes.get(session_id, [])),
            "episodes": [e.model_dump() for e in self._episodes.get(session_id, [])],
            "semantic_concepts": [c.model_dump() for c in self.get_concepts_with_retention(limit=25)],
            "knowledge_relations": [r.model_dump() for r in self.graph.list_relations(limit=30)],
            "graph_stats": self.graph.stats(),
        }
