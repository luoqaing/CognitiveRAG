"""LangGraph StateGraph implementing Self-RAG / Corrective-RAG (CRAG) closed loop.

Flow:
  recall_memory -> retrieve_evidence -> grade_evidence
    -> [low evidence & retries < 1] rewrite_and_retrieve -> grade_evidence
    -> [sufficient evidence] synthesize_answer -> check_faithfulness
    -> [low faithfulness & retries < 1] refine_answer -> consolidate_memory
    -> [faithful] consolidate_memory -> END
"""

from __future__ import annotations

from typing import Any, List, TypedDict

from langgraph.graph import END, StateGraph

from cognitiverag.evaluation.ragas_eval import RagasEvaluator
from cognitiverag.llm.embeddings import tokenize_bilingual
from cognitiverag.models import MemoryContextBundle, RetrievedChunk


class SelfRAGState(TypedDict, total=False):
    session_id: str
    question: str
    resolved_query: str
    top_k: int
    use_hybrid: bool
    memory_bundle: MemoryContextBundle
    retrieved_chunks: List[RetrievedChunk]
    expanded_queries: List[str]
    hyde_document: str
    evidence_score: float
    rewrite_attempts: int
    answer: str
    faithfulness_score: float
    refine_attempts: int
    extracted_concepts: List[str]
    episode_id: str
    workflow_trace: List[str]


def build_self_rag_graph(agent: Any):
    """Compile a LangGraph StateGraph bound to a CognitiveLearningAgent instance."""
    evaluator = RagasEvaluator(embedder=agent.embedder)

    def recall_memory(state: SelfRAGState) -> SelfRAGState:
        sid = state["session_id"]
        q = state["question"]
        resolved = agent._contextualize_query(sid, q)
        bundle = agent.memory.recall_context(session_id=sid, query=resolved)
        trace = list(state.get("workflow_trace", [])) + ["recall_memory"]
        return {
            "resolved_query": resolved,
            "memory_bundle": bundle,
            "rewrite_attempts": 0,
            "refine_attempts": 0,
            "workflow_trace": trace,
        }

    def retrieve_evidence(state: SelfRAGState) -> SelfRAGState:
        query = state["resolved_query"]
        top_k = state.get("top_k") or agent.config.top_k
        use_hybrid = state.get("use_hybrid", True)
        mem = state["memory_bundle"]
        boost_concepts = [c.name for c in mem.semantic_concepts]

        if use_hybrid:
            chunks, qbundle = agent.retriever.retrieve_hybrid(
                query=query,
                top_k=top_k,
                enable_multi_query=True,
                enable_hyde=True,
                boost_concepts=boost_concepts,
            )
            if agent.reranker is not None:
                chunks = agent.reranker.rerank(query, chunks, top_k=top_k)
            expanded = qbundle.expanded_queries
            hyde = qbundle.hyde_document
        else:
            chunks = agent.retriever.retrieve_vector_only(query=query, top_k=top_k)
            expanded = [query]
            hyde = ""

        trace = list(state.get("workflow_trace", [])) + ["retrieve_evidence"]
        return {
            "retrieved_chunks": chunks,
            "expanded_queries": expanded,
            "hyde_document": hyde,
            "workflow_trace": trace,
        }

    def grade_evidence(state: SelfRAGState) -> SelfRAGState:
        chunks = state.get("retrieved_chunks", [])
        q_terms = set(tokenize_bilingual(state["question"], drop_stopwords=True))
        if not chunks or not q_terms:
            score = 0.0
        else:
            top_text = " ".join(c.chunk.text for c in chunks[:2])
            c_terms = set(tokenize_bilingual(top_text, drop_stopwords=True))
            score = len(q_terms & c_terms) / max(1, len(q_terms))
        trace = list(state.get("workflow_trace", [])) + [f"grade_evidence({score:.2f})"]
        return {"evidence_score": round(score, 4), "workflow_trace": trace}

    def route_after_grade(state: SelfRAGState) -> str:
        if (
            state.get("use_hybrid", True)
            and state.get("evidence_score", 0.0) < 0.25
            and state.get("rewrite_attempts", 0) < 1
        ):
            return "rewrite_and_retrieve"
        return "synthesize_answer"

    def rewrite_and_retrieve(state: SelfRAGState) -> SelfRAGState:
        # Broaden query with graph reasoning concepts when initial evidence coverage is weak
        mem = state["memory_bundle"]
        extra_concepts = " ".join(c.name for c in mem.semantic_concepts[:3])
        rewritten = f"{state['question']} {extra_concepts}".strip()
        top_k = state.get("top_k") or agent.config.top_k
        chunks, qbundle = agent.retriever.retrieve_hybrid(
            query=rewritten,
            top_k=top_k,
            enable_multi_query=True,
            enable_hyde=True,
        )
        trace = list(state.get("workflow_trace", [])) + ["rewrite_and_retrieve"]
        return {
            "resolved_query": rewritten,
            "retrieved_chunks": chunks,
            "expanded_queries": qbundle.expanded_queries,
            "hyde_document": qbundle.hyde_document,
            "rewrite_attempts": state.get("rewrite_attempts", 0) + 1,
            "workflow_trace": trace,
        }

    def synthesize_answer(state: SelfRAGState) -> SelfRAGState:
        ans = agent.llm.synthesize_answer(
            state["question"],
            state.get("retrieved_chunks", []),
            state["memory_bundle"],
        )
        trace = list(state.get("workflow_trace", [])) + ["synthesize_answer"]
        return {"answer": ans, "workflow_trace": trace}

    def check_faithfulness(state: SelfRAGState) -> SelfRAGState:
        chunks = state.get("retrieved_chunks", [])
        f_score = evaluator.score_faithfulness(state.get("answer", ""), chunks) if chunks else 1.0
        trace = list(state.get("workflow_trace", [])) + [f"check_faithfulness({f_score:.2f})"]
        return {"faithfulness_score": f_score, "workflow_trace": trace}

    def route_after_faithfulness(state: SelfRAGState) -> str:
        if (
            state.get("retrieved_chunks")
            and state.get("faithfulness_score", 1.0) < 0.78
            and state.get("refine_attempts", 0) < 1
        ):
            return "refine_answer"
        return "consolidate_memory"

    def refine_answer(state: SelfRAGState) -> SelfRAGState:
        # Strictly ground answer in top-1 evidence chunk if self-check flagged low faithfulness
        chunks = state.get("retrieved_chunks", [])
        top = chunks[0]
        cite = f"[{top.chunk.doc_title} §{' > '.join(top.chunk.heading_path) or 'Body'}]"
        refined = f"{top.chunk.text.strip()} {cite}"
        f_score = evaluator.score_faithfulness(refined, chunks)
        trace = list(state.get("workflow_trace", [])) + [f"refine_answer({f_score:.2f})"]
        return {
            "answer": refined,
            "faithfulness_score": f_score,
            "refine_attempts": state.get("refine_attempts", 0) + 1,
            "workflow_trace": trace,
        }

    def consolidate_memory(state: SelfRAGState) -> SelfRAGState:
        sid = state["session_id"]
        q = state["question"]
        ans = state.get("answer", "")
        chunks = state.get("retrieved_chunks", [])

        combined_turn = f"{q}\n{ans}"
        turn_concepts, turn_rels = agent.llm.extract_concepts_and_relations(combined_turn)
        concept_names = [c.name for c in turn_concepts]
        agent.memory.consolidate_semantic_knowledge(turn_concepts, turn_rels)

        agent.memory.add_working_turn(sid, role="user", content=q, concepts=concept_names)
        agent.memory.add_working_turn(sid, role="assistant", content=ans, concepts=concept_names)

        cited_docs = list(dict.fromkeys(rc.chunk.doc_id for rc in chunks))
        ep = agent.memory.record_episode(
            session_id=sid,
            question=q,
            answer_summary=ans,
            cited_doc_ids=cited_docs,
            concepts=concept_names,
        )
        trace = list(state.get("workflow_trace", [])) + ["consolidate_memory"]
        return {
            "extracted_concepts": concept_names,
            "episode_id": ep.episode_id,
            "workflow_trace": trace,
        }

    graph = StateGraph(SelfRAGState)
    graph.add_node("recall_memory", recall_memory)
    graph.add_node("retrieve_evidence", retrieve_evidence)
    graph.add_node("grade_evidence", grade_evidence)
    graph.add_node("rewrite_and_retrieve", rewrite_and_retrieve)
    graph.add_node("synthesize_answer", synthesize_answer)
    graph.add_node("check_faithfulness", check_faithfulness)
    graph.add_node("refine_answer", refine_answer)
    graph.add_node("consolidate_memory", consolidate_memory)

    graph.set_entry_point("recall_memory")
    graph.add_edge("recall_memory", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "grade_evidence")
    graph.add_conditional_edges(
        "grade_evidence",
        route_after_grade,
        {
            "rewrite_and_retrieve": "rewrite_and_retrieve",
            "synthesize_answer": "synthesize_answer",
        },
    )
    graph.add_edge("rewrite_and_retrieve", "grade_evidence")
    graph.add_edge("synthesize_answer", "check_faithfulness")
    graph.add_conditional_edges(
        "check_faithfulness",
        route_after_faithfulness,
        {
            "refine_answer": "refine_answer",
            "consolidate_memory": "consolidate_memory",
        },
    )
    graph.add_edge("refine_answer", "consolidate_memory")
    graph.add_edge("consolidate_memory", END)
    return graph.compile()
