"""Statistical analytics, confidence intervals, trend spike detection, and hypothesis tests."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def wilson_confidence_interval(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Compute proportion and 95% Wilson score confidence interval (in percentages)."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = successes / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half_width = (z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total)) / denom
    return (
        round(p * 100, 2),
        round(max(0.0, center - half_width) * 100, 2),
        round(min(1.0, center + half_width) * 100, 2),
    )


def compute_sentiment_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute overall sentiment counts, percentages, and 95% Wilson CIs."""
    total = int(len(df))
    counts = df["Sentiment"].value_counts().to_dict() if "Sentiment" in df.columns else {}
    breakdown: Dict[str, Dict[str, Any]] = {}
    for label in ("Positive", "Neutral", "Negative"):
        c = int(counts.get(label, 0))
        pct, lo, hi = wilson_confidence_interval(c, total)
        breakdown[label] = {
            "count": c,
            "pct": pct,
            "ci_95_low": lo,
            "ci_95_high": hi,
        }

    mean_score = round(float(df["Score"].mean()), 3) if "Score" in df.columns and df["Score"].notna().any() else None
    median_len = round(float(df["Review_Length"].median()), 1) if "Review_Length" in df.columns else None

    return {
        "total_reviews": total,
        "unique_products": int(df["ProductId"].nunique()) if "ProductId" in df.columns else 0,
        "mean_score": mean_score,
        "median_review_words": median_len,
        "breakdown": breakdown,
    }


def compute_monthly_trends(
    df: pd.DataFrame,
    min_monthly_reviews: int = 30,
    z_threshold: float = 1.8,
) -> pd.DataFrame:
    """Aggregate monthly sentiment trends and flag statistically significant negative spikes."""
    if "YearMonth" not in df.columns or "Sentiment" not in df.columns:
        return pd.DataFrame()

    valid = df.dropna(subset=["YearMonth"]).copy()
    if valid.empty:
        return pd.DataFrame()

    ct = pd.crosstab(valid["YearMonth"], valid["Sentiment"])
    for col in ("Positive", "Neutral", "Negative"):
        if col not in ct.columns:
            ct[col] = 0
    ct["Total"] = ct[["Positive", "Neutral", "Negative"]].sum(axis=1)
    ct = ct[ct["Total"] >= min_monthly_reviews].copy()
    if ct.empty:
        return pd.DataFrame()

    ct["Negative_Pct"] = (ct["Negative"] / ct["Total"] * 100).round(2)
    ct["Positive_Pct"] = (ct["Positive"] / ct["Total"] * 100).round(2)

    if "Score" in valid.columns:
        avg_scores = valid.groupby("YearMonth")["Score"].mean().round(3)
        ct["Mean_Score"] = ct.index.map(avg_scores)

    ct = ct.sort_index().reset_index().rename(columns={"index": "YearMonth"})

    # Spike detection on Negative_Pct using rolling baseline or global z-score
    mean_neg = ct["Negative_Pct"].mean()
    std_neg = ct["Negative_Pct"].std(ddof=1)
    if pd.notna(std_neg) and std_neg > 0:
        ct["Neg_ZScore"] = ((ct["Negative_Pct"] - mean_neg) / std_neg).round(2)
        ct["Spike_Alert"] = ct["Neg_ZScore"] >= z_threshold
    else:
        ct["Neg_ZScore"] = 0.0
        ct["Spike_Alert"] = False

    return ct


def compute_product_complaints(
    df: pd.DataFrame,
    min_reviews: int = 20,
    top_n: int = 15,
) -> pd.DataFrame:
    """Rank products by Wilson lower-bound negative rate to avoid small-sample noise."""
    if "ProductId" not in df.columns or "Sentiment" not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby("ProductId")
        .agg(
            Total_Reviews=("Sentiment", "count"),
            Negative_Count=("Sentiment", lambda s: int((s == "Negative").sum())),
            Positive_Count=("Sentiment", lambda s: int((s == "Positive").sum())),
            Mean_Score=("Score", "mean") if "Score" in df.columns else ("Sentiment", "count"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["Total_Reviews"] >= min_reviews].copy()
    if grouped.empty:
        return grouped

    rates = [
        wilson_confidence_interval(int(row["Negative_Count"]), int(row["Total_Reviews"]))
        for _, row in grouped.iterrows()
    ]
    grouped["Negative_Pct"] = [r[0] for r in rates]
    grouped["Neg_Wilson_Low_Pct"] = [r[1] for r in rates]
    grouped["Positive_Pct"] = (grouped["Positive_Count"] / grouped["Total_Reviews"] * 100).round(2)
    if "Score" in df.columns:
        grouped["Mean_Score"] = grouped["Mean_Score"].round(3)

    return grouped.sort_values(
        ["Neg_Wilson_Low_Pct", "Negative_Count"], ascending=[False, False]
    ).head(top_n).reset_index(drop=True)


def run_statistical_tests(
    df: pd.DataFrame,
    aspect_summary_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run non-parametric and contingency hypothesis tests on review behavior."""
    results: Dict[str, Any] = {}

    if {"Sentiment", "Review_Length"}.issubset(df.columns):
        neg_len = df.loc[df["Sentiment"] == "Negative", "Review_Length"].dropna()
        pos_len = df.loc[df["Sentiment"] == "Positive", "Review_Length"].dropna()
        if len(neg_len) >= 10 and len(pos_len) >= 10:
            u_stat, p_val = stats.mannwhitneyu(neg_len, pos_len, alternative="two-sided")
            results["length_vs_sentiment"] = {
                "test": "Mann-Whitney U (Negative vs Positive Review Length)",
                "neg_median_words": round(float(neg_len.median()), 1),
                "pos_median_words": round(float(pos_len.median()), 1),
                "neg_mean_words": round(float(neg_len.mean()), 1),
                "pos_mean_words": round(float(pos_len.mean()), 1),
                "u_statistic": float(u_stat),
                "p_value": float(p_val),
                "significant_at_0_05": bool(p_val < 0.05),
            }

    if {"Score", "Review_Length"}.issubset(df.columns):
        sub = df[["Score", "Review_Length"]].dropna()
        if len(sub) >= 20:
            rho, p_val = stats.spearmanr(sub["Review_Length"], sub["Score"])
            results["length_score_corr"] = {
                "test": "Spearman Rank Correlation (Review Length vs Star Rating)",
                "spearman_rho": round(float(rho), 4),
                "p_value": float(p_val),
                "note": "Observational correlation; does not imply causation.",
            }

    if aspect_summary_df is not None and not aspect_summary_df.empty and len(aspect_summary_df) >= 2:
        table = aspect_summary_df[["Positive", "Neutral", "Negative"]].values
        if (table.sum(axis=1) > 0).all() and (table.sum(axis=0) > 0).all():
            chi2, p_val, dof, _ = stats.chi2_contingency(table)
            results["aspect_sentiment_chi2"] = {
                "test": "Chi-Square Independence (Aspect Category vs Sentiment)",
                "chi2_statistic": round(float(chi2), 2),
                "dof": int(dof),
                "p_value": float(p_val),
                "significant_at_0_05": bool(p_val < 0.05),
            }

    return results
