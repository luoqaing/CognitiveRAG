"""End-to-end tests for CognitiveLearningAgent, Learning Reports, and Ragas Evaluation."""

from pathlib import Path

from cognitiverag.agent import CognitiveLearningAgent
from cognitiverag.evaluation import run_ragas_comparison
from sample_docs.generate_sample_pdf import generate_sample_pdf


def test_learning_agent_pdf_qa_and_report_generation(tmp_path: Path) -> None:
    pdf_path = generate_sample_pdf(tmp_path / "study.pdf")
    agent = CognitiveLearningAgent()

    info = agent.ingest_file(pdf_path, title="CognitiveRAG Guide")
    assert info["chunk_count"] >= 2
    assert info["concepts_extracted"] >= 1

    r1 = agent.ask("How does the bionic cognitive memory organize working, episodic, and semantic memory?", session_id="alice")
    assert "Working Memory" in r1.answer or "Episodic Memory" in r1.answer
    assert r1.episode_id.startswith("ep_")

    # Follow-up question relying on cognitive memory
    r2 = agent.ask("How does hybrid retrieval improve its precision?", session_id="alice")
    assert len(r2.retrieved_chunks) >= 1
    assert len(r2.memory_used.working_turns) >= 2

    report = agent.generate_learning_report("alice")
    assert report.total_episodes == 2
    assert "CognitiveRAG Learning Report" in report.markdown_report
    assert "Chronological Learning Journey" in report.markdown_report


def test_ragas_comparison_shows_clear_precision_gain_and_high_faithfulness() -> None:
    report = run_ragas_comparison()
    assert report.dataset_size >= 8
    assert report.optimized_avg["context_precision"] > report.baseline_avg["context_precision"]
    assert report.optimized_avg["faithfulness"] >= 0.85
    assert report.optimized_avg["answer_relevancy"] >= 0.85
