"""Tests for LangGraph Self-RAG workflow, Parent-Child chunking, Ebbinghaus curve, jieba, SSE & Graph API."""

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from cognitiverag.agent import CognitiveLearningAgent
from cognitiverag.api.server import create_app
from cognitiverag.llm.embeddings import tokenize_bilingual
from cognitiverag.memory.cognitive_memory import compute_ebbinghaus_retention


def test_langgraph_self_rag_and_parent_child_chunking() -> None:
    agent = CognitiveLearningAgent()
    md = """# 混合检索与认知记忆架构

## 1. 父子块语义检索
父子块策略利用小粒度语义子块在 Qdrant 和 BM25 中进行高精度召回，在生成答案时自动关联完整父级章节上下文。

## 2. 艾宾浩斯遗忘曲线
系统基于时间衰减函数与复习次数动态计算每个核心概念的记忆保留度，并生成定制化复习测验清单。
"""
    info = agent.ingest_markdown(md, title="中文架构笔记")
    assert info["chunk_count"] >= 2
    chunks = agent.retriever.bm25.all_chunks()
    assert all(ch.parent_id is not None and len(ch.parent_text) > 0 for ch in chunks)

    # Verify jieba Chinese segmentation works cleanly
    toks = tokenize_bilingual("艾宾浩斯遗忘曲线与父子块语义检索")
    assert "艾宾浩斯" in toks or "遗忘" in toks

    resp = agent.ask("艾宾浩斯遗忘曲线如何计算记忆保留度？", session_id="zh_user")
    assert "recall_memory" in resp.workflow_trace
    assert "retrieve_evidence" in resp.workflow_trace
    assert any(step.startswith("grade_evidence") for step in resp.workflow_trace)
    assert any(step.startswith("check_faithfulness") for step in resp.workflow_trace)
    assert "consolidate_memory" in resp.workflow_trace
    assert resp.faithfulness_self_check >= 0.85


def test_ebbinghaus_forgetting_curve_decays_over_time() -> None:
    now = datetime.now(timezone.utc)
    recent = (now - timedelta(hours=1)).isoformat()
    old = (now - timedelta(hours=72)).isoformat()
    _, r_recent = compute_ebbinghaus_retention(recent, mention_count=1, now_utc=now)
    _, r_old = compute_ebbinghaus_retention(old, mention_count=1, now_utc=now)
    _, r_old_reviewed = compute_ebbinghaus_retention(old, mention_count=5, now_utc=now)
    assert r_recent > r_old
    assert r_old_reviewed > r_old


def test_sse_stream_graph_review_and_metrics_endpoints() -> None:
    client = TestClient(create_app())
    client.post(
        "/api/ingest/markdown",
        json={
            "title": "RAG Architecture",
            "markdown": "# HybridRAG\n\n## Reranker\nCrossEncoder reranks Qdrant and BM25 candidates for Neo4j graph synthesis.\n",
        },
    )
    stream_resp = client.post(
        "/api/ask/stream",
        json={"session_id": "s_sse", "question": "How does CrossEncoder work with Qdrant and BM25?"},
    )
    assert stream_resp.status_code == 200
    assert "workflow_trace" in stream_resp.text
    assert '"event": "done"' in stream_resp.text

    g = client.get("/api/graph")
    assert g.status_code == 200
    assert len(g.json()["nodes"]) >= 1

    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert m.json()["aggregate"]["total_queries"] >= 1
