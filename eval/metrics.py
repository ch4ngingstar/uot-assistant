"""Evaluation metrics.

Retrieval (document-level relevance, k = number of retrieved passages):
  Hit@k        1 if any relevant document appears in the top k
  Recall@k     share of the relevant documents that appear in the top k
  Precision@k  share of the top-k passages that come from a relevant document
  MRR          1 / rank of the first relevant passage
  nDCG@k       rank-aware gain, ideal ordering = all relevant first

Generation:
  Token F1     SQuAD-style overlap between answer and reference (Arabic-normalised)
  Fact recall  share of the reference key facts that appear in the answer
  Citation precision  share of cited passages that come from a relevant document
  Abstention   precision / recall / F1 of refusing unanswerable questions
"""
import math
import re
from collections import Counter

from uot_rag.text import normalize_for_search, tokenize


def retrieval_metrics(retrieved_docs: list[str], gold: set[str], k: int) -> dict:
    top = retrieved_docs[:k]
    rel = [1 if d in gold else 0 for d in top]
    found = {d for d in top if d in gold}
    first = next((i for i, r in enumerate(rel, start=1) if r), None)
    # document-level gain: a gold document earns credit only at its first
    # (highest-ranked) passage, so DCG can never exceed the ideal DCG
    seen, gains = set(), []
    for d in top:
        gains.append(1 if d in gold and d not in seen else 0)
        seen.add(d)
    dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))
    # ideal: one relevant passage per gold document at the top ranks
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return {
        f"hit@{k}": 1.0 if found else 0.0,
        # normalised by min(|gold|, k): many documents carry identical text (the
        # same grading table is printed in every module form), and a top-k list
        # can hold at most k of them
        f"recall@{k}": len(found) / min(len(gold), k) if gold else 0.0,
        f"precision@{k}": sum(rel) / len(top) if top else 0.0,
        "mrr": 1.0 / first if first else 0.0,
        f"ndcg@{k}": dcg / idcg if idcg else 0.0,
    }


def _answer_tokens(text: str) -> list[str]:
    text = re.sub(r"\[\d+\]", " ", text)  # citations are not content
    return tokenize(text)


def token_f1(prediction: str, reference: str) -> float:
    p, r = _answer_tokens(prediction), _answer_tokens(reference)
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _fact_present(fact: str, answer_norm: str, answer_tokens: set[str]) -> bool:
    f = normalize_for_search(fact).strip()
    if f and f in answer_norm:
        return True
    toks = tokenize(fact)
    # multi-word facts: accept if (almost) all content words appear
    return bool(toks) and sum(t in answer_tokens for t in toks) / len(toks) >= 0.8


def fact_recall(answer: str, facts: list[str]) -> float:
    """Each fact may list equivalent spellings separated by '||'
    (e.g. "20 أيلول||20 September||20/9") - any one of them counts."""
    if not facts:
        return 0.0
    norm = normalize_for_search(answer)
    toks = set(_answer_tokens(answer))
    hit = sum(any(_fact_present(alt, norm, toks) for alt in f.split("||")) for f in facts)
    return hit / len(facts)


def binary_prf(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "accuracy": (tp + tn) / len(y_true) if y_true else 0.0}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    i = (len(v) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)
