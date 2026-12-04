"""Dual embedding engine: OpenAI API & high-precision local semantic hashing embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import math
import os
import re
from typing import Dict, List, Optional

import numpy as np

from cognitiverag.config import CognitiveRAGConfig, LLMMode

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.-]+|[\u4e00-\u9fff]")
_CN_WORD_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "with",
    "and", "or", "by", "at", "as", "from", "that", "this", "it", "its", "what", "how", "why",
    "which", "when", "where", "does", "do", "can", "into", "about", "using", "use", "used",
    "的", "了", "在", "是", "和", "与", "对", "中", "将", "通过", "如何", "什么", "哪些", "为什么",
}

# Lightweight domain synonym / concept canonicalization map to bridge lexical gaps in local mode
_SEMANTIC_ALIASES: Dict[str, List[str]] = {
    "rag": ["retrieval", "augmented", "generation", "检索", "增强", "召回"],
    "bm25": ["lexical", "sparse", "keyword", "tf", "idf", "词法", "稀疏"],
    "vector": ["dense", "embedding", "semantic", "cosine", "qdrant", "向量", "语义"],
    "hybrid": ["dual", "fusion", "rrf", "reciprocal", "双路", "融合"],
    "hyde": ["hypothetical", "document", "embedding", "假设文档"],
    "memory": ["working", "episodic", "semantic", "cognitive", "bionic", "记忆", "工作", "情景"],
    "graph": ["neo4j", "knowledge", "entity", "relation", "hop", "图谱", "推理"],
    "chunk": ["split", "segment", "hierarchy", "markdown", "heading", "分块", "切分"],
    "parse": ["unstructured", "pdf", "layout", "table", "markdown", "解析", "版面"],
    "ragas": ["faithfulness", "precision", "recall", "relevancy", "hallucination", "评估", "幻觉", "忠实度"],
    "attention": ["transformer", "self", "query", "key", "value", "softmax", "注意力"],
    "hallucination": ["faithfulness", "grounding", "citation", "verify", "幻觉", "忠实"],
}


_JIEBA = None
_JIEBA_CHECKED = False


def _get_jieba():
    global _JIEBA, _JIEBA_CHECKED
    if not _JIEBA_CHECKED:
        _JIEBA_CHECKED = True
        try:
            import jieba

            jieba.setLogLevel(40)
            _JIEBA = jieba
        except Exception:
            _JIEBA = None
    return _JIEBA


def tokenize_bilingual(text: str, drop_stopwords: bool = True) -> List[str]:
    """Tokenize English words + Chinese jieba terms/bigrams for bilingual retrieval."""
    raw_tokens: List[str] = []
    lowered = text.lower()

    for m in _TOKEN_RE.finditer(lowered):
        tok = m.group(0).strip(".,;:!?()[]{}\"'")
        if not tok:
            continue
        if drop_stopwords and tok in _STOPWORDS:
            continue
        raw_tokens.append(tok)

    # Use jieba search-mode segmentation for accurate Chinese technical terms, fallback to bigrams
    jb = _get_jieba()
    for m in _CN_WORD_RE.finditer(lowered):
        seq = m.group(0)
        if jb is not None:
            for seg in jb.lcut_for_search(seq):
                seg = seg.strip()
                if len(seg) >= 2 and not (drop_stopwords and seg in _STOPWORDS):
                    raw_tokens.append(seg)
        else:
            for i in range(len(seq) - 1):
                bg = seq[i : i + 2]
                if not (drop_stopwords and bg in _STOPWORDS):
                    raw_tokens.append(bg)
    return raw_tokens


class EmbeddingProvider(ABC):
    dim: int

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


class LocalSemanticEmbeddingProvider(EmbeddingProvider):
    """Deterministic local dense embedding combining word/n-gram features + synonym projection.

    Requires zero external downloads or GPU while producing discriminative L2-normalized vectors
    suitable for Qdrant cosine search, semantic chunking, and Ragas similarity evaluation.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self._reverse_alias: Dict[str, str] = {}
        for canonical, aliases in _SEMANTIC_ALIASES.items():
            self._reverse_alias[canonical] = canonical
            for alias in aliases:
                self._reverse_alias[alias] = canonical

    def _hash_index_sign(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        idx = val % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return idx, sign

    def _embed_one(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize_bilingual(text, drop_stopwords=True)
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        # Sublinear TF weighting for tokens, bigrams, char trigrams, and semantic concepts
        tf: Dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1

        for tok, count in tf.items():
            w = 1.0 + math.log(count)
            idx, sign = self._hash_index_sign(f"w:{tok}")
            vec[idx] += sign * w * 1.4

            # Semantic alias projection
            canonical = self._reverse_alias.get(tok)
            if canonical:
                c_idx, c_sign = self._hash_index_sign(f"sem:{canonical}")
                vec[c_idx] += c_sign * w * 1.1

            # Character 3-grams for morphological tolerance (e.g. chunk/chunking/chunks)
            if len(tok) >= 4 and tok.isascii():
                for i in range(len(tok) - 2):
                    g = tok[i : i + 3]
                    g_idx, g_sign = self._hash_index_sign(f"c3:{g}")
                    vec[g_idx] += g_sign * (0.28 * w)

        # Phrase bigrams boost exact multi-word technical terms
        for i in range(len(tokens) - 1):
            bg = f"bg:{tokens[i]}_{tokens[i + 1]}"
            b_idx, b_sign = self._hash_index_sign(bg)
            vec[b_idx] += b_sign * 0.9

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible dense embedding client."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        dim: int = 1536,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url
        self.model = model
        self.dim = dim
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.api_key:
                raise ValueError("OPENAI_API_KEY required for OpenAIEmbeddingProvider")
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        client = self._get_client()
        resp = client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in resp.data]
        if vectors:
            self.dim = len(vectors[0])
        return vectors


def create_embedding_provider(config: CognitiveRAGConfig) -> EmbeddingProvider:
    if config.llm_mode == LLMMode.OPENAI and (config.openai_api_key or os.getenv("OPENAI_API_KEY")):
        return OpenAIEmbeddingProvider(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            model=config.openai_embedding_model,
            dim=config.embedding_dim,
        )
    return LocalSemanticEmbeddingProvider(dim=config.embedding_dim)
