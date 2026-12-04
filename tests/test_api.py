"""FastAPI endpoint tests for CognitiveRAG."""

from fastapi.testclient import TestClient

from cognitiverag.api.server import create_app


def test_cognitiverag_api_flow() -> None:
    client = TestClient(create_app())

    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200

    ing = client.post(
        "/api/ingest/markdown",
        json={
            "title": "Memory Notes",
            "markdown": "# Cognitive Memory\n\n## Episodic\nEpisodic memory links Q&A sessions in Neo4j via NEXT_EPISODE.\n",
        },
    )
    assert ing.status_code == 200
    assert ing.json()["chunk_count"] >= 1

    qa = client.post(
        "/api/ask",
        json={"session_id": "api_u1", "question": "How does Episodic memory link sessions in Neo4j?"},
    )
    assert qa.status_code == 200
    assert "NEXT_EPISODE" in qa.json()["answer"]

    mem = client.get("/api/memory/api_u1")
    assert mem.status_code == 200
    assert mem.json()["episodic_count"] == 1

    rep = client.get("/api/report/api_u1")
    assert rep.status_code == 200
    assert "CognitiveRAG Learning Report" in rep.json()["markdown_report"]
