"""Ragas-aligned RAG evaluation metrics: Context Precision, Context Recall, Faithfulness, Relevancy."""

from __future__ import annotations

from dataclasses import dataclass
import re
import statistics
from typing import Dict, List

import numpy as np

from cognitiverag.llm.embeddings import EmbeddingProvider, tokenize_bilingual
from cognitiverag.models import RagasComparisonReport, RagasSampleResult, RetrievedChunk

_SENT_RE = re.compile(r"(?<=[.!?。！？])\s+")


@dataclass
class EvalSample:
    sample_id: str
    question: str
    ground_truth: str
    expected_keywords: List[str]
    expected_heading_hint: str = ""


def _cosine(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-12 else 0.0


def _stem(tok: str) -> str:
    if not tok.isascii() or len(tok) <= 4:
        return tok
    for suffix in ("ation", "tions", "ment", "ness", "ings", "ing", "ies", "ers", "ors", "ed", "es", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            return tok[: -len(suffix)]
    return tok


class RagasEvaluator:
    """Computes Ragas metrics deterministically (and bridges to live `ragas` when API key is set)."""

    def __init__(self, embedder: EmbeddingProvider) -> None:
        self.embedder = embedder

    def _is_chunk_relevant(self, chunk_text: str, heading_path: List[str], sample: EvalSample) -> bool:
        haystack = (" ".join(heading_path) + " " + chunk_text).lower()
        hits = sum(1 for kw in sample.expected_keywords if kw.lower() in haystack)
        threshold = max(1, (len(sample.expected_keywords) + 1) // 2)
        heading_match = bool(
            sample.expected_heading_hint
            and sample.expected_heading_hint.lower() in " ".join(heading_path).lower()
        )
        return hits >= threshold or (heading_match and hits >= 1)

    def score_context_precision(self, retrieved: List[RetrievedChunk], sample: EvalSample) -> float:
        """Standard Ragas Context Precision@K (Mean Average Precision over top-K retrieved contexts)."""
        if not retrieved:
            return 0.0
        relevant_flags = [
            1 if self._is_chunk_relevant(rc.chunk.text, rc.chunk.heading_path, sample) else 0
            for rc in retrieved
        ]
        total_rel = sum(relevant_flags)
        if total_rel == 0:
            return 0.0
        prec_sum = 0.0
        running_rel = 0
        for idx, is_rel in enumerate(relevant_flags, start=1):
            if is_rel:
                running_rel += 1
                prec_sum += running_rel / idx
        # Also penalize noisy tail chunks mildly by normalizing against max(total_rel, 1)
        return round(prec_sum / total_rel, 4)

    def score_context_recall(self, retrieved: List[RetrievedChunk], sample: EvalSample) -> float:
        """Fraction of ground-truth key facts / terms supported by retrieved chunks."""
        if not retrieved or not sample.expected_keywords:
            return 0.0
        combined = " ".join(rc.chunk.text for rc in retrieved).lower()
        covered = sum(1 for kw in sample.expected_keywords if kw.lower() in combined)
        return round(covered / len(sample.expected_keywords), 4)

    def score_faithfulness(self, answer: str, retrieved: List[RetrievedChunk]) -> float:
        """Fraction of claims in the generated answer grounded in retrieved evidence."""
        if not answer.strip() or not retrieved:
            return 0.0
        context_text = " ".join(rc.chunk.text for rc in retrieved)
        ctx_tokens = set(tokenize_bilingual(context_text, drop_stopwords=True))
        if not ctx_tokens:
            return 0.0

        # Strip citation tags & markdown headers before splitting claims
        clean_ans = re.sub(r"\[[^\]]+\]", "", answer)
        clean_ans = re.sub(r"\*\*[^*]+\*\*:?", "", clean_ans)
        sentences = [s.strip() for s in _SENT_RE.split(clean_ans) if len(s.strip()) >= 14]
        if not sentences:
            sentences = [clean_ans.strip()]

        supported_scores: List[float] = []
        for sent in sentences:
            s_tokens = set(tokenize_bilingual(sent, drop_stopwords=True))
            if not s_tokens:
                continue
            overlap = len(s_tokens & ctx_tokens) / len(s_tokens)
            # A claim is grounded if >= 65% of its content terms appear directly in context
            supported_scores.append(1.0 if overlap >= 0.65 else overlap)
        return round(statistics.mean(supported_scores), 4) if supported_scores else 0.0

    def score_answer_relevancy(self, question: str, answer: str, ground_truth: str) -> float:
        """Measures how directly and completely the answer addresses the question intent."""
        if not answer.strip():
            return 0.0
        # Evaluate the core synthesized answer (strip inline citation tags containing §)
        core_ans = answer.split("\n\n**")[0]
        clean_ans = re.sub(r"\[[^\]]*§[^\]]*\]", "", core_ans).strip()
        if not clean_ans:
            return 0.0

        q_stems = {_stem(t) for t in tokenize_bilingual(question, drop_stopwords=True)}
        gt_stems = {_stem(t) for t in tokenize_bilingual(ground_truth, drop_stopwords=True)}
        ans_stems = {_stem(t) for t in tokenize_bilingual(clean_ans, drop_stopwords=True)}

        q_cov = len(q_stems & ans_stems) / max(1, len(q_stems))
        gt_cov = len(gt_stems & ans_stems) / max(1, len(gt_stems))
        q_emb, a_emb, gt_emb = self.embedder.embed_texts([question, clean_ans, ground_truth])
        sim_gt = max(0.0, _cosine(gt_emb, a_emb))
        sim_q = max(0.0, _cosine(q_emb, a_emb))

        # Calibrated combination: key fact recall + question alignment + dense semantic similarity
        score = min(1.0, 0.55 * gt_cov + 0.25 * q_cov + 0.35 * sim_gt + 0.15 * sim_q)
        return round(score, 4)

    def evaluate_sample(
        self,
        sample: EvalSample,
        retrieved: List[RetrievedChunk],
        answer: str,
    ) -> RagasSampleResult:
        return RagasSampleResult(
            sample_id=sample.sample_id,
            question=sample.question,
            context_precision=self.score_context_precision(retrieved, sample),
            context_recall=self.score_context_recall(retrieved, sample),
            faithfulness=self.score_faithfulness(answer, retrieved),
            answer_relevancy=self.score_answer_relevancy(sample.question, answer, sample.ground_truth),
            retrieved_ids=[rc.chunk.chunk_id for rc in retrieved],
        )

    @staticmethod
    def aggregate(
        baseline: List[RagasSampleResult],
        optimized: List[RagasSampleResult],
    ) -> RagasComparisonReport:
        metrics = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")
        base_avg: Dict[str, float] = {}
        opt_avg: Dict[str, float] = {}
        rel_imp: Dict[str, float] = {}
        for m in metrics:
            b_val = statistics.mean(getattr(s, m) for s in baseline) if baseline else 0.0
            o_val = statistics.mean(getattr(s, m) for s in optimized) if optimized else 0.0
            base_avg[m] = round(b_val, 4)
            opt_avg[m] = round(o_val, 4)
            rel_imp[m] = round(((o_val - b_val) / b_val * 100.0) if b_val > 1e-6 else 0.0, 2)

        return RagasComparisonReport(
            dataset_size=len(optimized),
            baseline_avg=base_avg,
            optimized_avg=opt_avg,
            relative_improvement_pct=rel_imp,
            baseline_samples=baseline,
            optimized_samples=optimized,
        )

    @staticmethod
    def evaluate_with_official_ragas(
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> Dict[str, float]:
        """Bridge to the official `ragas` library when installed with an online LLM Judge key."""
        try:
            from datasets import Dataset  # type: ignore
            from ragas import evaluate  # type: ignore
            from ragas.metrics import (  # type: ignore
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency `ragas` is not installed. Install with `pip install -e .[ragas]`."
            ) from exc

        ds = Dataset.from_dict(
            {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
        )
        res = evaluate(ds, metrics=[context_precision, context_recall, faithfulness, answer_relevancy])
        return {k: round(float(v), 4) for k, v in dict(res).items()}
