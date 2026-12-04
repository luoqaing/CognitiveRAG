"""LangChain semantic-aware hierarchical chunking preserving Markdown structure & context."""

from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np
from langchain_text_splitters import MarkdownHeaderTextSplitter

from cognitiverag.llm.embeddings import EmbeddingProvider
from cognitiverag.models import DocumentChunk, ParsedDocument

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|\n{2,}")


def _cosine(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


class SemanticHierarchicalChunker:
    """Two-stage splitter: LangChain MarkdownHeaderTextSplitter + semantic sentence boundary grouping."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        max_chars: int = 680,
        min_chars: int = 120,
        similarity_threshold: float = 0.18,
    ) -> None:
        self.embedder = embedder
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.similarity_threshold = similarity_threshold
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "H1"),
                ("##", "H2"),
                ("###", "H3"),
                ("####", "H4"),
            ],
            strip_headers=False,
        )

    def _semantic_split_text(self, text: str) -> List[str]:
        clean = text.strip()
        if len(clean) <= self.max_chars:
            return [clean] if clean else []

        # Keep Markdown tables intact as single atomic chunks when reasonable
        if "|" in clean and "---" in clean and len(clean) <= self.max_chars * 2:
            return [clean]

        units = [u.strip() for u in _SENTENCE_BOUNDARY.split(clean) if u.strip()]
        if len(units) <= 1:
            # Hard fallback split on whitespace
            pieces = []
            for start in range(0, len(clean), self.max_chars):
                pieces.append(clean[start : start + self.max_chars].strip())
            return [p for p in pieces if p]

        embeddings = self.embedder.embed_texts(units)
        chunks: List[str] = []
        current: List[str] = [units[0]]
        current_len = len(units[0])

        for idx in range(1, len(units)):
            sent = units[idx]
            sim = _cosine(embeddings[idx - 1], embeddings[idx])
            exceeds_max = current_len + len(sent) + 1 > self.max_chars
            semantic_shift = (sim < self.similarity_threshold) and (current_len >= self.min_chars)

            if exceeds_max or semantic_shift:
                chunks.append(" ".join(current).strip())
                # Keep 1-sentence semantic overlap when forced by max_chars (not topic shift)
                if exceeds_max and not semantic_shift and len(current[-1]) < self.max_chars // 3:
                    current = [current[-1], sent]
                    current_len = len(current[0]) + len(sent) + 1
                else:
                    current = [sent]
                    current_len = len(sent)
            else:
                current.append(sent)
                current_len += len(sent) + 1

        if current:
            chunks.append(" ".join(current).strip())
        return chunks

    def chunk_document(self, parsed_doc: ParsedDocument) -> List[DocumentChunk]:
        """Split a ParsedDocument into hierarchy-aware semantic chunks with breadcrumb context."""
        lc_docs = self._header_splitter.split_text(parsed_doc.markdown)
        if not lc_docs:
            lc_docs_raw: List[Tuple[List[str], str]] = [([parsed_doc.title], parsed_doc.markdown)]
        else:
            lc_docs_raw = []
            for d in lc_docs:
                meta = d.metadata or {}
                path = [meta[k] for k in ("H1", "H2", "H3", "H4") if k in meta and meta[k]]
                if not path:
                    path = [parsed_doc.title]
                lc_docs_raw.append((path, d.page_content))

        chunks: List[DocumentChunk] = []
        chunk_idx = 0
        for sec_idx, (heading_path, section_text) in enumerate(lc_docs_raw):
            # Strip duplicate leading markdown headings from body while preserving heading_path breadcrumb
            body_lines = [ln for ln in section_text.splitlines() if not re.match(r"^#{1,4}\s+", ln)]
            body = "\n".join(body_lines).strip()
            if not body:
                continue

            parent_id = f"{parsed_doc.doc_id}_sec_{sec_idx:03d}"
            sub_texts = self._semantic_split_text(body)
            breadcrumb = " > ".join(heading_path)
            for st in sub_texts:
                contextualized = f"[{parsed_doc.title} | {breadcrumb}]\n{st}"
                chunks.append(
                    DocumentChunk(
                        doc_id=parsed_doc.doc_id,
                        doc_title=parsed_doc.title,
                        heading_path=list(heading_path),
                        chunk_index=chunk_idx,
                        page_number=1,
                        text=st,
                        contextualized_text=contextualized,
                        parent_id=parent_id,
                        parent_text=body[:2400],
                        char_count=len(st),
                        metadata={
                            "parser_backend": parsed_doc.parser_backend,
                            "breadcrumb": breadcrumb,
                            "parent_id": parent_id,
                        },
                    )
                )
                chunk_idx += 1

        return chunks
