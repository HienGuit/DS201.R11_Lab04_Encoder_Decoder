"""Độ đo đánh giá dịch máy tiếng Việt (ROUGE-L)."""

from __future__ import annotations

from rouge_score import rouge_scorer

from src.data import normalize_and_tokenize


class VietnameseTokenizer:

    def tokenize(self, text: str) -> list[str]:
        return normalize_and_tokenize(text)


def _create_rouge_scorer() -> rouge_scorer.RougeScorer:
    return rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=False,
        tokenizer=VietnameseTokenizer(),
    )


def score_rouge_l(pred: str, ref: str) -> dict[str, float]:
    scorer = _create_rouge_scorer()
    scores = scorer.score(ref, pred)["rougeL"]
    return {
        "rougeL_precision": float(scores.precision),
        "rougeL_recall": float(scores.recall),
        "rougeL_f1": float(scores.fmeasure),
    }


def evaluate_translations(preds: list[str], refs: list[str]) -> dict[str, float]:
    if len(preds) != len(refs):
        raise ValueError(f"Mismatched prediction/reference lengths: {len(preds)} vs {len(refs)}")
    if not preds:
        return {
            "rougeL_f1": 0.0,
            "rougeL_precision": 0.0,
            "rougeL_recall": 0.0,
        }

    scorer = _create_rouge_scorer()
    total_p = 0.0
    total_r = 0.0
    total_f1 = 0.0

    for pred, ref in zip(preds, refs):
        res = scorer.score(ref, pred)["rougeL"]
        total_p += res.precision
        total_r += res.recall
        total_f1 += res.fmeasure

    n = float(len(preds))
    return {
        "rougeL_f1": total_f1 / n,
        "rougeL_precision": total_p / n,
        "rougeL_recall": total_r / n,
    }
