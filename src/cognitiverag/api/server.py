"""FastAPI backend, SSE Streaming, Interactive Knowledge Graph Visualizer & Memory Console."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterator, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from cognitiverag import __version__
from cognitiverag.agent import CognitiveLearningAgent
from cognitiverag.config import CognitiveRAGConfig
from cognitiverag.evaluation import run_ragas_comparison


class IngestMarkdownRequest(BaseModel):
    title: str
    markdown: str


class AskRequest(BaseModel):
    question: str
    session_id: str = "default"
    top_k: int = Field(default=4, ge=1, le=12)
    use_hybrid: bool = True


UI_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>CognitiveRAG — LangGraph Self-RAG &amp; Knowledge Graph Console</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; background: #0b1120; color: #e2e8f0; }
    header { padding: 16px 26px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; }
    h1 { margin: 0; font-size: 19px; color: #34d399; }
    main { max-width: 1220px; margin: 20px auto; padding: 0 18px; display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    .full { grid-column: 1 / -1; }
    label { display: block; font-size: 13px; color: #94a3b8; margin: 8px 0 4px; }
    input, textarea { width: 100%; box-sizing: border-box; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 8px 10px; font-size: 14px; }
    button { margin-top: 10px; margin-right: 8px; background: #10b981; color: #022c22; border: none; border-radius: 6px; padding: 8px 13px; cursor: pointer; font-weight: 700; }
    button.secondary { background: #38bdf8; color: #082f49; }
    button.amber { background: #f59e0b; color: #1c1917; }
    pre { background: #020617; padding: 12px; border-radius: 8px; overflow: auto; max-height: 320px; font-size: 12px; color: #cbd5e1; white-space: pre-wrap; }
    svg { width: 100%; height: 290px; background: #020617; border-radius: 8px; border: 1px solid #334155; margin-top: 10px; }
  </style>
</head>
<body>
  <header>
    <h1>CognitiveRAG — LangGraph Self-RAG, Ebbinghaus Memory &amp; Knowledge Graph</h1>
    <span>v__VERSION__</span>
  </header>
  <main>
    <div class="card">
      <h3>1. Ingest PDF / Markdown Document</h3>
      <label>Upload PDF or Markdown File</label>
      <input type="file" id="fileInput" accept=".pdf,.md,.txt" />
      <button onclick="uploadFile()">Parse &amp; Index File</button>
      <label>Or Paste Markdown Text</label>
      <input id="mdTitle" value="Study Notes" />
      <textarea id="mdBody" rows="3" placeholder="# Heading&#10;Paste technical notes here..."></textarea>
      <button class="secondary" onclick="ingestMarkdown()">Ingest Markdown</button>
      <pre id="ingestOut">No document ingested yet.</pre>
    </div>

    <div class="card">
      <h3>2. LangGraph Self-RAG Assistant (SSE Streaming)</h3>
      <label>Session ID</label>
      <input id="sessionId" value="learner_01" />
      <label>Question</label>
      <textarea id="question" rows="2" placeholder="Ask a deep technical question..."></textarea>
      <button onclick="askStream()">Ask (SSE Stream)</button>
      <button class="secondary" onclick="loadMemory()">3-Tier Memory</button>
      <button class="amber" onclick="getReport()">Learning Report &amp; Quiz</button>
      <button class="secondary" onclick="loadMetrics()">Telemetry</button>
      <pre id="qaOut">Ready.</pre>
    </div>

    <div class="card full">
      <h3>3. Interactive Knowledge Graph Visualizer (Neo4j / NetworkX)</h3>
      <button onclick="renderGraph()">Refresh Knowledge Graph</button>
      <button class="secondary" onclick="runRagas()">Run Ragas Comparison</button>
      <svg id="kgSvg" viewBox="0 0 960 290"></svg>
      <pre id="evalOut">Graph &amp; Ragas output area.</pre>
    </div>
  </main>
  <script>
    async function uploadFile() {
      const f = document.getElementById('fileInput').files[0];
      if (!f) return alert('Select a file first');
      const fd = new FormData();
      fd.append('file', f);
      const r = await fetch('/api/ingest/file', { method: 'POST', body: fd });
      document.getElementById('ingestOut').textContent = JSON.stringify(await r.json(), null, 2);
      renderGraph();
    }
    async function ingestMarkdown() {
      const r = await fetch('/api/ingest/markdown', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ title: document.getElementById('mdTitle').value, markdown: document.getElementById('mdBody').value })
      });
      document.getElementById('ingestOut').textContent = JSON.stringify(await r.json(), null, 2);
      renderGraph();
    }
    async function askStream() {
      const out = document.getElementById('qaOut');
      out.textContent = '';
      const r = await fetch('/api/ask/stream', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          session_id: document.getElementById('sessionId').value,
          question: document.getElementById('question').value,
          use_hybrid: true
        })
      });
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        out.textContent += dec.decode(value, {stream: true});
      }
      renderGraph();
    }
    async function loadMemory() {
      const sid = encodeURIComponent(document.getElementById('sessionId').value);
      const r = await fetch('/api/memory/' + sid);
      document.getElementById('qaOut').textContent = JSON.stringify(await r.json(), null, 2);
    }
    async function getReport() {
      const sid = encodeURIComponent(document.getElementById('sessionId').value);
      const r = await fetch('/api/report/' + sid);
      const data = await r.json();
      document.getElementById('qaOut').textContent = data.markdown_report || JSON.stringify(data, null, 2);
    }
    async function loadMetrics() {
      const r = await fetch('/api/metrics');
      document.getElementById('qaOut').textContent = JSON.stringify(await r.json(), null, 2);
    }
    async function renderGraph() {
      const r = await fetch('/api/graph');
      const g = await r.json();
      const svg = document.getElementById('kgSvg');
      svg.innerHTML = '';
      const nodes = g.nodes.slice(0, 14);
      const pos = {};
      nodes.forEach((n, i) => {
        const angle = (2 * Math.PI * i) / Math.max(1, nodes.length);
        pos[n.name] = { x: 480 + 330 * Math.cos(angle), y: 145 + 100 * Math.sin(angle) };
      });
      g.edges.forEach(e => {
        if (!pos[e.source] || !pos[e.target]) return;
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', pos[e.source].x); line.setAttribute('y1', pos[e.source].y);
        line.setAttribute('x2', pos[e.target].x); line.setAttribute('y2', pos[e.target].y);
        line.setAttribute('stroke', '#38bdf8'); line.setAttribute('stroke-opacity', '0.55');
        svg.appendChild(line);
      });
      nodes.forEach(n => {
        const p = pos[n.name];
        const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        c.setAttribute('cx', p.x); c.setAttribute('cy', p.y); c.setAttribute('r', 14);
        c.setAttribute('fill', '#10b981');
        svg.appendChild(c);
        const t = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        t.setAttribute('x', p.x); t.setAttribute('y', p.y - 18);
        t.setAttribute('fill', '#f8fafc'); t.setAttribute('font-size', '11'); t.setAttribute('text-anchor', 'middle');
        t.textContent = n.name.slice(0, 22);
        svg.appendChild(t);
      });
      document.getElementById('evalOut').textContent = `Graph loaded: ${g.nodes.length} concepts, ${g.edges.length} relations.`;
    }
    async function runRagas() {
      document.getElementById('evalOut').textContent = 'Running Ragas evaluation...';
      const r = await fetch('/api/eval/ragas', { method: 'POST' });
      document.getElementById('evalOut').textContent = JSON.stringify(await r.json(), null, 2);
    }
  </script>
</body>
</html>
"""


def create_app(config: Optional[CognitiveRAGConfig] = None) -> FastAPI:
    app = FastAPI(title="CognitiveRAG API", version=__version__)
    agent = CognitiveLearningAgent(config=config or CognitiveRAGConfig())

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return UI_HTML.replace("__VERSION__", __version__)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "documents_indexed": len(agent.documents),
            "graph": agent.graph_store.stats(),
        }

    @app.post("/api/ingest/markdown")
    def ingest_markdown(req: IngestMarkdownRequest) -> Dict[str, Any]:
        if not req.markdown.strip():
            raise HTTPException(status_code=400, detail="Markdown content cannot be empty.")
        return agent.ingest_markdown(req.markdown, title=req.title)

    @app.post("/api/ingest/file")
    async def ingest_file(
        file: UploadFile = File(...),
        title: Optional[str] = Form(default=None),
    ) -> Dict[str, Any]:
        suffix = Path(file.filename or "upload.txt").suffix or ".txt"
        raw_bytes = await file.read()
        with tempfile.TemporaryDirectory(prefix="cograg_up_") as tmp:
            dst = Path(tmp) / f"doc{suffix}"
            dst.write_bytes(raw_bytes)
            return agent.ingest_file(dst, title=title or Path(file.filename or "Document").stem)

    @app.post("/api/ask")
    def ask(req: AskRequest) -> Dict[str, Any]:
        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
        resp = agent.ask(
            question=req.question,
            session_id=req.session_id,
            top_k=req.top_k,
            use_hybrid=req.use_hybrid,
        )
        return resp.model_dump()

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
        resp = agent.ask(
            question=req.question,
            session_id=req.session_id,
            top_k=req.top_k,
            use_hybrid=req.use_hybrid,
        )

        def _gen() -> Iterator[str]:
            yield f"data: {json.dumps({'event': 'workflow_trace', 'trace': resp.workflow_trace}, ensure_ascii=False)}\n\n"
            for tok in resp.answer.split(" "):
                yield f"data: {json.dumps({'event': 'token', 'text': tok + ' '}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'event': 'done', 'episode_id': resp.episode_id, 'faithfulness': resp.faithfulness_self_check, 'concepts': resp.extracted_concepts}, ensure_ascii=False)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/api/graph")
    def get_graph() -> Dict[str, Any]:
        nodes = [c.model_dump() for c in agent.memory.get_concepts_with_retention(limit=40)]
        edges = [r.model_dump() for r in agent.graph_store.list_relations(limit=60)]
        return {"nodes": nodes, "edges": edges, "stats": agent.graph_store.stats()}

    @app.get("/api/review")
    def get_due_review(threshold: float = 0.80) -> Dict[str, Any]:
        due = agent.memory.get_due_for_review(retention_threshold=threshold)
        return {"due_count": len(due), "concepts": [c.model_dump() for c in due]}

    @app.get("/api/metrics")
    def get_metrics(limit: int = 20) -> Dict[str, Any]:
        return agent.session_store.metrics_summary(limit=limit)

    @app.get("/api/memory/{session_id}")
    def inspect_memory(session_id: str) -> Dict[str, Any]:
        return agent.memory.inspect_memory(session_id)

    @app.get("/api/report/{session_id}")
    def learning_report(session_id: str) -> Dict[str, Any]:
        return agent.generate_learning_report(session_id).model_dump()

    @app.post("/api/eval/ragas")
    def eval_ragas() -> Dict[str, Any]:
        report = run_ragas_comparison()
        return report.model_dump()

    return app


app = create_app()
