"""Multi-Query Expansion (MQE) and Hypothetical Document Embeddings (HyDE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from cognitiverag.llm.provider import LLMProvider


@dataclass
class EnhancedQueryBundle:
    original: str
    expanded_queries: List[str]
    hyde_document: str


class QueryEnhancer:
    """Produces multi-perspective search queries and a HyDE synthetic passage."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def enhance(
        self,
        question: str,
        enable_multi_query: bool = True,
        enable_hyde: bool = True,
        num_queries: int = 3,
    ) -> EnhancedQueryBundle:
        queries = (
            self.llm.expand_queries(question, n=num_queries)
            if enable_multi_query
            else [question]
        )
        hyde_doc = self.llm.generate_hyde(question) if enable_hyde else ""
        return EnhancedQueryBundle(
            original=question,
            expanded_queries=queries,
            hyde_document=hyde_doc,
        )
