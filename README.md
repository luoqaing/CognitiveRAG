<div align="center">

# CognitiveRAG — 基于多维认知记忆与高精度 RAG 的智能文档问答系统

**LangGraph Self-RAG 闭环 × 三级仿生认知记忆 × 双路混合检索**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Self--RAG-FF6F00)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-DC244C)](https://qdrant.tech/)
[![Neo4j](https://img.shields.io/badge/GraphDB-Neo4j-008CC1?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

</div>

---

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [Ragas 评测对比结果](#ragas-评测对比结果)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
  - [1. 本地零依赖安装与启动](#1-本地零依赖安装与启动)
  - [2. 环境变量配置（离线 / 生产后端切换）](#2-环境变量配置离线--生产后端切换)
  - [3. Docker Compose 一键部署](#3-docker-compose-一键部署)
  - [4. CLI 命令行使用](#4-cli-命令行使用)
  - [5. Web 控制台与 REST / SSE 接口](#5-web-控制台与-rest--sse-接口)
  - [6. 运行测试与 Ragas 评估](#6-运行测试与-ragas-评估)
- [开源协议](#开源协议)

---

## 项目简介

**CognitiveRAG** 是一个面向深度学习与研究场景的智能文档问答助手。系统将**仿生认知记忆（工作 / 情景 / 语义）**、**LangGraph Self-RAG 闭环编排**与**高保真文档解析和双路混合检索**结合，支持从复杂 PDF / Markdown 文档中提取结构化知识、追踪跨轮学习历程、构建可推理知识图谱，并自动生成带艾宾浩斯遗忘提醒的学习报告。

系统默认支持**零外部基础设施离线运行**（Qdrant `:memory:` + 嵌入式 NetworkX 图谱 + 本地确定性语义引擎），同时支持通过 `.env` 或 Docker Compose 一键切换至 **OpenAI + 独立 Qdrant + Neo4j + Cross-Encoder Reranker** 生产架构。

## 核心特性

- **LangGraph Self-RAG / CRAG 有界闭环**：基于 `StateGraph` 编排 `记忆召回 → 混合检索 → 证据相关性自评 → 答案生成 → 忠实度自检 → 记忆巩固`；证据不足时结合图谱概念自动二次改写补召回，忠实度不足时自动回退核心证据重写，有效抑制模型幻觉。
- **三级仿生认知记忆与艾宾浩斯遗忘曲线**：
  - **工作记忆**：滑动窗口维护近期对话与上下文指代消解；
  - **情景记忆**：双写至 Qdrant（语义召回历史问答）与 Neo4j/图谱（时序 `NEXT_EPISODE` 事件链）；
  - **语义记忆**：沉淀核心概念与 `REQUIRES` / `PART_OF` / `COMPARED_WITH` 逻辑边，结合遗忘曲线 $R(t)=e^{-\Delta t/S}$ 评估掌握度并生成复习测验清单。
- **高保真结构化解析与 Parent-Child 语义分块**：优先使用 Unstructured（可选）与 PyMuPDF 字体版面及表格检测引擎提取洁净 Markdown；结合 LangChain `MarkdownHeaderTextSplitter` 与相邻句余弦相似度边界切分构建父子块索引，完整保留文档层级与上下文逻辑。
- **双路混合召回与可插拔精排**：集成 `jieba` 中文分词 BM25 与 Qdrant 向量双路检索，融合 RRF（Reciprocal Rank Fusion）、多查询扩展（MQE）、假设文档嵌入（HyDE）与 HTTP Cross-Encoder Reranker 接口。
- **交互式知识图谱与完整可观测性**：FastAPI 提供 SSE 流式问答、内置交互式 SVG 知识图谱渲染、SQLite 会话/延迟/忠实度遥测及官方 `ragas` 在线评测桥接。

## 系统架构

```mermaid
flowchart TD
    DOC[PDF / Markdown 文档] --> PARSER[高保真解析器<br/>Unstructured / PyMuPDF 版面与表格]
    PARSER --> CHUNK[LangChain 语义层级与 Parent-Child 分块]
    CHUNK --> QDRANT[Qdrant 向量索引]
    CHUNK --> BM25[Jieba 分词 BM25 索引]
    CHUNK --> KG[Neo4j / NetworkX 知识图谱]

    Q[用户提问] --> LG1[1. recall_memory<br/>三级仿生记忆召回]
    LG1 --> LG2[2. retrieve_evidence<br/>MQE + HyDE + 双路 RRF + Reranker]
    QDRANT --> LG2
    BM25 --> LG2
    LG2 --> LG3{3. grade_evidence<br/>证据充足?}
    LG3 -- 否 --> REW[rewrite_and_retrieve<br/>图谱概念增强二次检索] --> LG3
    LG3 -- 是 --> LG4[4. synthesize_answer<br/>严格引用生成]
    LG4 --> LG5{5. check_faithfulness<br/>忠实度达标?}
    LG5 -- 否 --> REF[refine_answer<br/>核心证据重写] --> LG6
    LG5 -- 是 --> LG6[6. consolidate_memory<br/>更新图谱与遗忘曲线]
    LG6 --> REP[结构化学习报告 & 自测题]
```

## Ragas 评测对比结果

在自建多文档 QA 基准测试集（[`ragas_benchmark_results.json`](./ragas_benchmark_results.json)）上，对比 **Baseline（固定窗口切分 + 单路向量检索）** 与 **Optimized（语义层级分块 + BM25/Qdrant 混合召回 + MQE + HyDE）**：

| Ragas 评估指标 | Baseline（单路向量） | Optimized（CognitiveRAG） | 相对提升 |
| --- | :---: | :---: | :---: |
| **Context Precision**（上下文精确度） | 0.6354 | **0.9375** | **+47.54%** |
| **Context Recall**（上下文召回率） | 0.9437 | **1.0000** | **+5.96%** |
| **Faithfulness**（忠实度） | 1.0000 | **1.0000** | 达标（≥ 0.85） |
| **Answer Relevancy**（答案相关性） | 0.7614 | **0.8745** | **+14.85%** |

## 项目结构

```text
CognitiveRAG/
├── .github/workflows/ci.yml              # CI 单测与 Ragas 指标回归门禁
├── sample_docs/
│   ├── generate_sample_pdf.py            # 示例多栏/表格技术 PDF 生成脚本
│   └── cognitive_rag_guide.pdf           # 示例 PDF 文档
├── src/cognitiverag/
│   ├── agent/
│   │   ├── langgraph_workflow.py         # LangGraph Self-RAG / CRAG 状态机
│   │   └── learning_agent.py             # 文档学习助手编排与学习报告生成
│   ├── api/server.py                     # FastAPI 服务、SSE 流式问答与 SVG 图谱台
│   ├── evaluation/
│   │   ├── ragas_eval.py                 # Ragas 四维指标引擎与官方 ragas 桥接
│   │   └── benchmark_dataset.py          # Baseline vs Optimized 对比基准
│   ├── ingestion/                        # Unstructured/PyMuPDF 解析与 Parent-Child 分块
│   ├── llm/                              # OpenAI 兼容客户端 & 本地语义引擎 / jieba 分词
│   ├── memory/                           # Qdrant 存储、Neo4j/NetworkX 图谱、遗忘曲线、SQLite
│   ├── retrieval/                        # BM25、MQE/HyDE、RRF 混合检索与 Reranker
│   ├── cli.py                            # CLI 入口
│   ├── config.py                         # 配置模型
│   └── models.py                         # 领域数据模型
├── tests/                                # 10 项单元与集成测试
├── docker-compose.yml                    # Qdrant + Neo4j + CognitiveRAG 一键编排
├── Dockerfile
├── .env.example
└── pyproject.toml
```

## 快速开始

### 1. 本地零依赖安装与启动

> 需要 **Python >= 3.11**

```bash
git clone https://github.com/luoqaing/CognitiveRAG.git
cd CognitiveRAG

# 创建并激活虚拟环境 (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\activate

# 安装基础依赖（含 LangGraph、Qdrant、PyMuPDF、Jieba 等）
pip install -e ".[dev]"

# 可选：安装 Unstructured 高级 PDF 解析或官方 Ragas 在线评测支持
# pip install -e ".[unstructured,ragas]"
```

### 2. 环境变量配置（离线 / 生产后端切换）

```bash
cp .env.example .env
```

| 变量名 | 离线默认 | 生产推荐值 | 说明 |
| --- | --- | --- | --- |
| `COGRAG_LLM_MODE` | `local` | `openai` | `local` 离线本地模式 / `openai` 兼容接口 |
| `OPENAI_API_KEY` | 空 | `sk-...` | OpenAI / DeepSeek API Key |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | 对应网关地址 | 兼容 OpenAI 格式的推理接口 |
| `COGRAG_QDRANT_MODE` | `memory` | `remote` / `local` | `memory` 内存 / `local` 磁盘 / `remote` 服务 |
| `COGRAG_QDRANT_URL` | `http://localhost:6333` | `http://qdrant:6333` | Qdrant 服务地址 |
| `COGRAG_GRAPH_MODE` | `embedded` | `neo4j` | `embedded`（NetworkX）/ `neo4j`（Bolt 图库） |
| `NEO4J_URI` | `bolt://localhost:7687` | `bolt://neo4j:7687` | Neo4j Bolt 连接地址 |
| `COGRAG_RERANK_URL` | 未设置 | Rerank API URL | 可选 Cross-Encoder HTTP `/rerank` 接口 |

### 3. Docker Compose 一键部署

如需启用完整的外部 **Qdrant + Neo4j + CognitiveRAG** 容器栈：

```bash
docker compose up -d --build
```

服务启动后访问 `http://localhost:8002`（Qdrant 控制台 `6333`，Neo4j 控制台 `7474`）。

### 4. CLI 命令行使用

```bash
# 1. 对示例 PDF 文档进行解析、多轮问答并生成学习报告
cognitiverag demo --file sample_docs/cognitive_rag_guide.pdf \
  --question "How does the bionic cognitive memory organize working, episodic, and semantic memory?"

# 2. 运行 Ragas Baseline vs Optimized 对比评测
cognitiverag eval

# 3. 启动 FastAPI + 交互式 Web 控制台
cognitiverag serve --port 8002
```

### 5. Web 控制台与 REST / SSE 接口

启动服务后打开 **`http://127.0.0.1:8002`**，即可在界面中上传 PDF/Markdown、发起 SSE 流式问答、查看三级记忆状态、浏览交互式 SVG 知识图谱，以及在线一键跑 Ragas 对比。

| 方法与路径 | 功能说明 |
| --- | --- |
| `GET /health` | 服务健康状态与已索引文档/图谱统计 |
| `POST /api/ingest/file` | 上传并解析 PDF / Markdown 文件 |
| `POST /api/ingest/markdown` | 直接导入 Markdown 文本 |
| `POST /api/ask` | 同步执行 LangGraph Self-RAG 问答 |
| `POST /api/ask/stream` | **SSE 流式问答**（推送状态轨迹 `workflow_trace` 与逐词响应） |
| `GET /api/memory/{session_id}` | 透视工作 / 情景 / 语义三级记忆与保留度 |
| `GET /api/graph` | 获取知识图谱概念节点与关系边 |
| `GET /api/review` | 获取艾宾浩斯遗忘曲线待复习知识点 |
| `GET /api/report/{session_id}` | 生成含掌握度与自测题的 Markdown 学习报告 |
| `GET /api/metrics` | 查询 SQLite QA 延迟与忠实度遥测 |
| `POST /api/eval/ragas` | 触发 Ragas 对比评测 |

### 6. 运行测试与 Ragas 评估

```bash
# 运行全部 10 项单元测试与接口测试
pytest -v

# 运行 Ragas 对比基准并导出 ragas_benchmark_results.json
python -m cognitiverag.evaluation.benchmark_dataset
```

---

## 开源协议

本项目基于 [MIT License](./LICENSE) 开源。
