"""Command-line interface for CognitiveRAG."""

from __future__ import annotations

import argparse
from pathlib import Path

from cognitiverag.agent import CognitiveLearningAgent
from cognitiverag.evaluation import run_ragas_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="CognitiveRAG CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Ingest a document, ask questions, and generate a learning report")
    p_demo.add_argument("--file", type=Path, required=True, help="Path to PDF or Markdown document")
    p_demo.add_argument("--question", action="append", default=[], help="Question(s) to ask")
    p_demo.add_argument("--session", default="cli_session")

    sub.add_parser("eval", help="Run Ragas Baseline vs Optimized comparison benchmark")

    p_serve = sub.add_parser("serve", help="Start FastAPI server and Web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8002)

    args = parser.parse_args()
    if args.cmd == "demo":
        agent = CognitiveLearningAgent()
        info = agent.ingest_file(args.file)
        print("Ingested:", info)
        questions = args.question or ["Summarize the key architecture components and retrieval strategy."]
        for q in questions:
            ans = agent.ask(q, session_id=args.session)
            print(f"\nQ: {q}\nA: {ans.answer}\nConcepts: {ans.extracted_concepts}")
        report = agent.generate_learning_report(args.session)
        print("\n" + report.markdown_report)
    elif args.cmd == "eval":
        rep = run_ragas_comparison()
        print("Baseline:", rep.baseline_avg)
        print("Optimized:", rep.optimized_avg)
        print("Improvement %:", rep.relative_improvement_pct)
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("cognitiverag.api.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
