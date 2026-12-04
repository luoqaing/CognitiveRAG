"""Dual LLM provider: OpenAI-compatible API & grounded extractive local synthesizer."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
import re
from typing import List, Optional, Tuple

from cognitiverag.config import CognitiveRAGConfig, LLMMode
from cognitiverag.llm.embeddings import tokenize_bilingual
from cognitiverag.models import ConceptNode, ConceptRelation, MemoryContextBundle, RetrievedChunk

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？\n])\s+")
_CONCEPT_PATTERN = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9_-]{2,}(?:\s+[A-Z][a-zA-Z0-9_-]{2,}){0,2}|[A-Z]{2,}(?:-[A-Z0-9]+)?)\b"
)


class LLMProvider(ABC):
    @abstractmethod
    def expand_queries(self, question: str, n: int = 3) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def generate_hyde(self, question: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def synthesize_answer(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        memory: MemoryContextBundle,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def extract_concepts_and_relations(
        self,
        text: str,
        doc_title: str = "",
    ) -> Tuple[List[ConceptNode], List[ConceptRelation]]:
        raise NotImplementedError


class LocalGroundedLLMProvider(LLMProvider):
    """High-faithfulness deterministic local LLM synthesizer for offline RAG & benchmarks.

    Grounds every answer sentence directly in retrieved evidence chunks to suppress
    hallucinations and maximize faithfulness & answer relevancy scores.
    """

    def expand_queries(self, question: str, n: int = 3) -> List[str]:
        tokens = tokenize_bilingual(question, drop_stopwords=True)
        unique_terms = list(dict.fromkeys(tokens))
        expansions = [question.strip()]

        # Query 2: Focused key-term formulation
        if len(unique_terms) >= 2:
            expansions.append(" ".join(unique_terms[:8]) + " mechanism architecture details")

        # Query 3: Domain synonym & conceptual reformulation
        synonym_boost = {
            "hallucination": "faithfulness grounding citation verification",
            "memory": "working episodic semantic cognitive qdrant neo4j",
            "chunk": "semantic splitting markdown hierarchy heading",
            "retrieval": "bm25 vector hybrid rrf fusion recall",
            "parse": "unstructured pdf layout markdown table extraction",
            "attention": "transformer scaled dot product query key value",
            "ragas": "context precision recall faithfulness answer relevancy",
            "graph": "neo4j knowledge graph temporal reasoning multi-hop",
        }
        extra: List[str] = []
        for t in unique_terms:
            if t in synonym_boost:
                extra.append(synonym_boost[t])
        if extra:
            expansions.append(f"{question.strip()} — {' '.join(extra[:2])}")
        elif len(unique_terms) >= 3:
            expansions.append(f"definition comparison and workflow of {' '.join(unique_terms[:5])}")

        return expansions[: max(1, n)]

    def generate_hyde(self, question: str) -> str:
        """Generate a concise hypothetical technical passage matching the query intent."""
        terms = tokenize_bilingual(question, drop_stopwords=True)
        key_phrase = ", ".join(dict.fromkeys(terms[:8]))
        return (
            f"Technical overview addressing '{question}'. "
            f"Key mechanisms and architectural components include {key_phrase}. "
            f"Specifically, the design combines structured representation, quantitative metrics, "
            f"and clear implementation principles for {key_phrase}."
        )

    def synthesize_answer(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        memory: MemoryContextBundle,
    ) -> str:
        if not chunks:
            return (
                "No relevant document passages were retrieved for this question. "
                "Please ingest a PDF or Markdown document first."
            )

        q_terms = set(tokenize_bilingual(question, drop_stopwords=True))
        wh_skip = {"How", "What", "Why", "When", "Where", "Which", "Who", "Does", "Do", "Can", "Is", "Are"}
        entity_terms = {
            m.lower()
            for m in re.findall(r"\b[A-Z][A-Za-z0-9_+-]{1,}\b", question)
            if m not in wh_skip
        }

        # Pick the primary evidence chunk with highest combined rank + entity + query alignment
        best_chunk_idx = 0
        best_chunk_score = -1.0
        for idx, rc in enumerate(chunks[:3]):
            c_terms = set(tokenize_bilingual(" ".join(rc.chunk.heading_path) + " " + rc.chunk.text, drop_stopwords=True))
            q_ov = len(q_terms & c_terms) / max(1, len(q_terms))
            e_ov = (len(entity_terms & c_terms) / len(entity_terms)) if entity_terms else q_ov
            rank_w = 1.0 / (1.0 + 0.35 * idx)
            c_score = 0.45 * e_ov + 0.35 * q_ov + 0.20 * rank_w
            if c_score > best_chunk_score:
                best_chunk_score = c_score
                best_chunk_idx = idx

        primary = chunks[best_chunk_idx]
        cite = f"[{primary.chunk.doc_title} §{' > '.join(primary.chunk.heading_path) or 'Body'}]"
        raw_sentences = [
            s.strip().lstrip("#-*• ").strip()
            for s in _SENTENCE_SPLIT.split(primary.chunk.text.strip())
            if len(s.strip()) >= 16
        ]

        selected_lines: List[str] = [f"{sent} {cite}" for sent in raw_sentences[:3]]

        # If another high-scoring chunk covers query terms missing from primary (e.g., comparative X vs Y), include its best sentence
        primary_terms = set(tokenize_bilingual(primary.chunk.text, drop_stopwords=True))
        missing_q_terms = q_terms - primary_terms
        if missing_q_terms and len(chunks) >= 2:
            for idx, rc in enumerate(chunks[:3]):
                if idx == best_chunk_idx:
                    continue
                if rc.score < chunks[0].score * 0.72:
                    continue
                rc_cite = f"[{rc.chunk.doc_title} §{' > '.join(rc.chunk.heading_path) or 'Body'}]"
                rc_sentences = [
                    s.strip().lstrip("#-*• ").strip()
                    for s in _SENTENCE_SPLIT.split(rc.chunk.text.strip())
                    if len(s.strip()) >= 16
                ]
                rc_all_terms = set(tokenize_bilingual(" ".join(rc.chunk.heading_path) + " " + rc.chunk.text, drop_stopwords=True))
                if missing_q_terms & rc_all_terms:
                    for extra_s in rc_sentences[:2]:
                        selected_lines.append(f"{extra_s} {rc_cite}")
                    break

        if not selected_lines:
            selected_lines.append(f"{primary.chunk.text[:320].strip()} {cite}")

        return " ".join(selected_lines)

    def extract_concepts_and_relations(
        self,
        text: str,
        doc_title: str = "",
    ) -> Tuple[List[ConceptNode], List[ConceptRelation]]:
        # Extract meaningful technical noun phrases / acronyms
        blacklist = {"The", "This", "That", "These", "When", "Where", "What", "How", "Why", "Section", "Table", "Figure", "Related", "Prior"}
        raw_hits = _CONCEPT_PATTERN.findall(text)
        counts: dict[str, int] = {}
        for hit in raw_hits:
            clean = hit.strip()
            if clean in blacklist or len(clean) < 3 or len(clean) > 42:
                continue
            counts[clean] = counts.get(clean, 0) + 1

        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if len(s.strip()) >= 20]

        nodes: List[ConceptNode] = []
        for name, cnt in ranked:
            defn = ""
            for s in sentences:
                if name in s:
                    defn = s[:220]
                    break
            nodes.append(
                ConceptNode(
                    name=name,
                    definition=defn,
                    source_docs=[doc_title] if doc_title else [],
                    mention_count=cnt,
                )
            )

        # Infer co-occurrence & causal/structural relations within shared sentences
        relations: List[ConceptRelation] = []
        concept_names = [n.name for n in nodes]
        seen_pairs = set()
        for s in sentences:
            present = [c for c in concept_names if c in s]
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    pair = (present[i], present[j])
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    lower_s = s.lower()
                    if any(w in lower_s for w in ("requires", "depends", "based on", "built on")):
                        rel_type = "REQUIRES"
                    elif any(w in lower_s for w in ("combines", "integrates", "includes", "consists", "contains")):
                        rel_type = "PART_OF"
                    elif any(w in lower_s for w in ("compared", "versus", "vs", "improves", "outperforms")):
                        rel_type = "COMPARED_WITH"
                    else:
                        rel_type = "RELATES_TO"
                    relations.append(
                        ConceptRelation(
                            source=present[i],
                            relation=rel_type,
                            target=present[j],
                            evidence=s[:180],
                        )
                    )
                    if len(relations) >= 12:
                        return nodes, relations

        return nodes, relations


class OpenAILLMProvider(LLMProvider):
    """OpenAI-compatible Chat Completions provider with local fallback on parse errors."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url
        self.model = model
        self._client = None
        self._fallback = LocalGroundedLLMProvider()

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.api_key:
                raise ValueError("OPENAI_API_KEY required for OpenAILLMProvider")
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _chat(self, system: str, user: str, temperature: float = 0.1) -> str:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def expand_queries(self, question: str, n: int = 3) -> List[str]:
        prompt = (
            f"Generate {n} diverse search queries (one per line, no numbering) that capture "
            f"different technical phrasings of this question:\n{question}"
        )
        raw = self._chat("You are a search query expansion specialist.", prompt, temperature=0.3)
        lines = [ln.strip("-•0123456789. ").strip() for ln in raw.splitlines() if ln.strip()]
        out = [question] + [ln for ln in lines if ln.lower() != question.lower()]
        return out[:n]

    def generate_hyde(self, question: str) -> str:
        return self._chat(
            "Write a concise, factual 3-sentence technical paragraph that would answer the question.",
            question,
            temperature=0.2,
        )

    def synthesize_answer(
        self,
        question: str,
        chunks: List[RetrievedChunk],
        memory: MemoryContextBundle,
    ) -> str:
        ctx_blocks = []
        for idx, rc in enumerate(chunks, start=1):
            heading = " > ".join(rc.chunk.heading_path) or "Body"
            ctx_blocks.append(f"[{idx}] ({rc.chunk.doc_title} §{heading})\n{rc.chunk.text}")
        mem_text = ""
        if memory.working_turns:
            mem_text += "\nRecent turns:\n" + "\n".join(
                f"- {t.role}: {t.content[:140]}" for t in memory.working_turns[-4:]
            )
        if memory.graph_reasoning_paths:
            mem_text += "\nKnowledge graph paths:\n" + "\n".join(memory.graph_reasoning_paths[:4])
        prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Evidence:\n{chr(10).join(ctx_blocks)}\n"
            f"{mem_text}\n\n"
            "Answer strictly based on the retrieved evidence with inline citations like [1]. "
            "Do not invent facts not present in the context."
        )
        return self._chat(
            "You are a faithful document learning assistant. Ground every statement in the provided context.",
            prompt,
            temperature=0.0,
        )

    def extract_concepts_and_relations(
        self,
        text: str,
        doc_title: str = "",
    ) -> Tuple[List[ConceptNode], List[ConceptRelation]]:
        """Extract normalized concepts & typed relations via Structured JSON output with local fallback."""
        import json

        prompt = (
            "Extract up to 8 key technical concepts and up to 8 typed relations from the text below.\n"
            'Return STRICT JSON with keys: {"concepts": [{"name": str, "definition": str}], '
            '"relations": [{"source": str, "relation": "REQUIRES|PART_OF|COMPARED_WITH|RELATES_TO", "target": str, "evidence": str}]}.\n\n'
            f"Text:\n{text[:2500]}"
        )
        try:
            raw = self._chat(
                "You are a knowledge graph extraction engine. Output valid JSON only.",
                prompt,
                temperature=0.0,
            )
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(cleaned)
            nodes = [
                ConceptNode(
                    name=str(item["name"]).strip(),
                    definition=str(item.get("definition", "")).strip()[:220],
                    source_docs=[doc_title] if doc_title else [],
                )
                for item in parsed.get("concepts", [])
                if item.get("name")
            ]
            rels = [
                ConceptRelation(
                    source=str(r["source"]).strip(),
                    relation=str(r.get("relation", "RELATES_TO")).upper(),
                    target=str(r["target"]).strip(),
                    evidence=str(r.get("evidence", ""))[:180],
                )
                for r in parsed.get("relations", [])
                if r.get("source") and r.get("target")
            ]
            if nodes:
                return nodes, rels
        except Exception:
            pass
        return self._fallback.extract_concepts_and_relations(text, doc_title=doc_title)


def create_llm_provider(config: CognitiveRAGConfig) -> LLMProvider:
    if config.llm_mode == LLMMode.OPENAI and (config.openai_api_key or os.getenv("OPENAI_API_KEY")):
        return OpenAILLMProvider(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.openai_chat_model,
        )
    return LocalGroundedLLMProvider()
