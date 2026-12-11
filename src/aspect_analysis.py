"""Aspect-Based Sentiment Analysis (ABSA) using clause segmentation and negation-aware scoring."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


ASPECT_LEXICON: Dict[str, Tuple[str, ...]] = {
    "Product Quality & Taste": (
        "taste", "tastes", "tasted", "flavor", "flavors", "flavour", "quality",
        "delicious", "yummy", "bitter", "bland", "sour", "salty", "sweet",
        "fresh", "stale", "mold", "moldy", "rotten", "texture", "ingredient",
        "ingredients", "rich", "smooth", "awful", "gross", "tasty", "aroma",
    ),
    "Delivery & Shipping": (
        "delivery", "delivered", "shipping", "shipped", "ship", "arrived",
        "arrive", "courier", "ups", "fedex", "usps", "prime", "late", "delay",
        "delayed", "tracking", "transit", "fast", "quick", "timely",
    ),
    "Packaging & Condition": (
        "package", "packaged", "packaging", "box", "boxes", "bag", "bags",
        "bottle", "jar", "can", "cans", "seal", "sealed", "broken", "crushed",
        "damaged", "dented", "leaked", "leak", "spilled", "melted", "open",
        "opened", "torn", "wrapper",
    ),
    "Price & Value": (
        "price", "priced", "pricing", "expensive", "overpriced", "cheap",
        "cost", "value", "worth", "money", "bargain", "deal", "affordable",
        "store", "grocery", "cheaper",
    ),
    "Customer Service": (
        "support", "service", "customer service", "seller", "vendor",
        "refund", "refunded", "return", "returned", "replace", "replacement",
        "response", "responded", "help", "helpful", "rude", "unhelpful",
    ),
    "Usability & Performance": (
        "work", "works", "worked", "working", "easy", "hard", "difficult",
        "brew", "dissolve", "dissolves", "mix", "mixes", "size", "portion",
        "instructions", "use", "usable", "crash", "crashes", "bug", "slow",
        "loading", "battery", "camera", "performance",
    ),
}

POSITIVE_OPINION_WORDS = {
    "good", "great", "excellent", "amazing", "awesome", "fantastic", "wonderful",
    "delicious", "tasty", "yummy", "fresh", "love", "loved", "loves", "best",
    "perfect", "nicely", "nice", "fast", "quick", "prompt", "timely", "helpful",
    "friendly", "affordable", "worth", "bargain", "reasonable", "smooth", "rich",
    "intact", "secure", "well", "recommend", "recommended", "happy", "satisfied",
    "superb", "pleasant", "solid", "clean", "convenient", "easy", "works",
}

NEGATIVE_OPINION_WORDS = {
    "bad", "poor", "terrible", "horrible", "awful", "worst", "disappointing",
    "disappointed", "stale", "moldy", "rotten", "expired", "bitter", "bland",
    "gross", "nasty", "inedible", "slow", "late", "delayed", "never", "missing",
    "broken", "crushed", "damaged", "dented", "leaked", "spilled", "melted",
    "torn", "opened", "expensive", "overpriced", "waste", "ripoff", "rude",
    "unhelpful", "useless", "defective", "crash", "crashes", "bug", "bugs",
    "fail", "failed", "hard", "difficult", "weak", "watery", "unpleasant",
}

NEGATORS = {
    "not", "no", "never", "neither", "nor", "hardly", "barely", "scarcely",
    "without", "don't", "dont", "didn't", "didnt", "doesn't", "doesnt",
    "wasn't", "wasnt", "weren't", "werent", "isn't", "isnt", "aren't",
    "arent", "won't", "wont", "wouldn't", "wouldnt", "couldn't", "couldnt",
    "can't", "cant",
}

INTENSIFIERS = {"very", "extremely", "super", "really", "too", "so", "quite", "totally"}

_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;]+|\b(?:but|however|although|though|yet|whereas|except)\b",
    flags=re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")


def _compile_aspect_patterns() -> Dict[str, re.Pattern[str]]:
    patterns: Dict[str, re.Pattern[str]] = {}
    for aspect, keywords in ASPECT_LEXICON.items():
        escaped = [re.escape(k) for k in sorted(keywords, key=len, reverse=True)]
        patterns[aspect] = re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)
    return patterns


_ASPECT_PATTERNS = _compile_aspect_patterns()


def score_clause_sentiment(clause: str) -> Tuple[str, float]:
    """Compute negation-aware polarity score for a single text clause."""
    tokens = _WORD_RE.findall(clause.lower())
    if not tokens:
        return "Neutral", 0.0

    score = 0.0
    for idx, tok in enumerate(tokens):
        weight = 0.0
        if tok in POSITIVE_OPINION_WORDS:
            weight = 1.0
        elif tok in NEGATIVE_OPINION_WORDS:
            weight = -1.0

        if weight == 0.0:
            continue

        window = tokens[max(0, idx - 3): idx]
        if any(w in NEGATORS for w in window):
            weight *= -1.0
        if any(w in INTENSIFIERS for w in window):
            weight *= 1.35

        score += weight

    if score >= 0.4:
        return "Positive", round(score, 3)
    if score <= -0.4:
        return "Negative", round(score, 3)
    return "Neutral", round(score, 3)


def analyze_review_aspects(
    text: str,
    fallback_sentiment: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Extract mentioned aspects and their clause-level sentiment from one review."""
    if not text or not str(text).strip():
        return []

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(str(text)) if c.strip()]
    aspect_scores: Dict[str, List[float]] = {}
    aspect_evidence: Dict[str, List[str]] = {}

    for clause in clauses:
        matched_aspects = [
            aspect for aspect, pat in _ASPECT_PATTERNS.items() if pat.search(clause)
        ]
        if not matched_aspects:
            continue

        _, c_score = score_clause_sentiment(clause)
        # If clause mentions an aspect with no explicit opinion word, softly inherit review sentiment
        if abs(c_score) < 0.1 and fallback_sentiment in {"Positive", "Negative"}:
            c_score = 0.5 if fallback_sentiment == "Positive" else -0.5

        for aspect in matched_aspects:
            aspect_scores.setdefault(aspect, []).append(c_score)
            aspect_evidence.setdefault(aspect, []).append(clause[:160])

    results: List[Dict[str, Any]] = []
    for aspect, scores in aspect_scores.items():
        mean_score = float(np.mean(scores))
        if mean_score >= 0.35:
            sent = "Positive"
        elif mean_score <= -0.35:
            sent = "Negative"
        else:
            sent = "Neutral"
        results.append(
            {
                "aspect": aspect,
                "sentiment": sent,
                "score": round(mean_score, 3),
                "evidence": aspect_evidence[aspect][0],
            }
        )
    return results


def analyze_corpus_aspects(
    df: pd.DataFrame,
    text_col: str = "Full_Review",
    sentiment_col: str = "Sentiment",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run aspect-based sentiment extraction across a review DataFrame.

    Returns:
        mentions_df: One row per (review, aspect) mention.
        summary_df: Aggregated counts and positive/negative rates per aspect.
    """
    records: List[Dict[str, Any]] = []
    has_sent = sentiment_col in df.columns
    has_id = "Id" in df.columns
    has_prod = "ProductId" in df.columns

    for idx, row in df.iterrows():
        text = str(row[text_col]) if pd.notna(row[text_col]) else ""
        fb = str(row[sentiment_col]) if has_sent and pd.notna(row[sentiment_col]) else None
        items = analyze_review_aspects(text, fallback_sentiment=fb)
        for item in items:
            records.append(
                {
                    "Review_Index": idx,
                    "Id": row["Id"] if has_id else idx,
                    "ProductId": row["ProductId"] if has_prod else "UNKNOWN",
                    "Aspect": item["aspect"],
                    "Aspect_Sentiment": item["sentiment"],
                    "Aspect_Score": item["score"],
                    "Evidence_Clause": item["evidence"],
                }
            )

    if not records:
        empty_summary = pd.DataFrame(
            columns=["Aspect", "Mentions", "Positive", "Neutral", "Negative", "Negative_Pct", "Positive_Pct"]
        )
        return pd.DataFrame(records), empty_summary

    mentions_df = pd.DataFrame(records)
    ct = pd.crosstab(mentions_df["Aspect"], mentions_df["Aspect_Sentiment"])
    for col in ("Positive", "Neutral", "Negative"):
        if col not in ct.columns:
            ct[col] = 0
    ct["Mentions"] = ct[["Positive", "Neutral", "Negative"]].sum(axis=1)
    ct["Positive_Pct"] = (ct["Positive"] / ct["Mentions"] * 100).round(2)
    ct["Negative_Pct"] = (ct["Negative"] / ct["Mentions"] * 100).round(2)
    summary_df = (
        ct[["Mentions", "Positive", "Neutral", "Negative", "Positive_Pct", "Negative_Pct"]]
        .sort_values("Mentions", ascending=False)
        .reset_index()
    )
    return mentions_df, summary_df


def evaluate_aspect_extractor(
    labeled_examples: List[Tuple[str, Dict[str, str]]],
) -> Dict[str, float]:
    """Evaluate aspect detection and aspect-level sentiment F1 on labeled examples.

    Each item is (review_text, {aspect_name: expected_sentiment}).
    """
    tp_detect = fp_detect = fn_detect = 0
    tp_sent = total_matched = 0

    for text, gold in labeled_examples:
        preds = {item["aspect"]: item["sentiment"] for item in analyze_review_aspects(text)}
        gold_aspects = set(gold.keys())
        pred_aspects = set(preds.keys())

        tp_detect += len(gold_aspects & pred_aspects)
        fp_detect += len(pred_aspects - gold_aspects)
        fn_detect += len(gold_aspects - pred_aspects)

        for asp in gold_aspects & pred_aspects:
            total_matched += 1
            if preds[asp] == gold[asp]:
                tp_sent += 1

    precision = tp_detect / max(tp_detect + fp_detect, 1)
    recall = tp_detect / max(tp_detect + fn_detect, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    sent_acc = tp_sent / max(total_matched, 1)

    return {
        "aspect_precision": round(precision, 4),
        "aspect_recall": round(recall, 4),
        "aspect_f1": round(f1, 4),
        "aspect_sentiment_accuracy": round(sent_acc, 4),
        "n_examples": len(labeled_examples),
    }
