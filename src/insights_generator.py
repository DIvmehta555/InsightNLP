"""Evidence-grounded business insights, recommendations, NL querying, and report export."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd

from src.aspect_analysis import ASPECT_LEXICON


RECOMMENDATION_MAP: Dict[str, str] = {
    "Delivery & Shipping": (
        "Audit fulfillment SLAs, carrier transit times, and shipping-delay root causes; "
        "set proactive delivery tracking alerts for high-delay regions."
    ),
    "Packaging & Condition": (
        "Upgrade protective inner packaging, tamper seals, and crush-resistant boxing "
        "for fragile or liquid items to cut transit damage."
    ),
    "Product Quality & Taste": (
        "Conduct batch-level quality assurance checks on top-complained SKUs, tighten "
        "freshness/expiration controls, and review supplier consistency."
    ),
    "Price & Value": (
        "Re-evaluate unit pricing, bundle sizes, and listing clarity around pack counts "
        "so customer value expectations match price."
    ),
    "Customer Service": (
        "Streamline refund/replacement workflows and reduce first-response times for "
        "damaged or missing-item tickets."
    ),
    "Usability & Performance": (
        "Improve usage/preparation instructions on product listings and packaging to "
        "reduce customer friction and misuse complaints."
    ),
}


def generate_grounded_insights(
    overview: Dict[str, Any],
    aspect_summary: pd.DataFrame,
    topic_breakdown: Optional[pd.DataFrame] = None,
    monthly_trends: Optional[pd.DataFrame] = None,
    stat_tests: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[str]]:
    """Generate strictly data-grounded insights and actionable business recommendations."""
    insights: List[str] = []
    recommendations: List[str] = []

    total = overview.get("total_reviews", 0)
    bd = overview.get("breakdown", {})
    pos = bd.get("Positive", {})
    neg = bd.get("Negative", {})
    neu = bd.get("Neutral", {})

    insights.append(
        f"Analyzed {total:,} reviews across {overview.get('unique_products', 0):,} products: "
        f"{pos.get('pct', 0)}% Positive (95% CI: {pos.get('ci_95_low', 0)}%–{pos.get('ci_95_high', 0)}%), "
        f"{neg.get('pct', 0)}% Negative (95% CI: {neg.get('ci_95_low', 0)}%–{neg.get('ci_95_high', 0)}%), "
        f"and {neu.get('pct', 0)}% Neutral."
    )

    if aspect_summary is not None and not aspect_summary.empty:
        total_neg_mentions = max(int(aspect_summary["Negative"].sum()), 1)
        by_neg_vol = aspect_summary.sort_values("Negative", ascending=False)
        top_complaint_row = by_neg_vol.iloc[0]
        top_aspect = str(top_complaint_row["Aspect"])
        top_neg_share = round(float(top_complaint_row["Negative"] / total_neg_mentions * 100), 1)
        insights.append(
            f"'{top_aspect}' is the #1 driver of negative aspect mentions "
            f"({int(top_complaint_row['Negative']):,} negative mentions, {top_neg_share}% of all negative aspect feedback; "
            f"{top_complaint_row['Negative_Pct']}% negative rate within mentions)."
        )

        # Highest negative rate aspect (minimum 10 mentions)
        qualified = aspect_summary[aspect_summary["Mentions"] >= 10].sort_values(
            "Negative_Pct", ascending=False
        )
        if not qualified.empty:
            worst_rate_row = qualified.iloc[0]
            if str(worst_rate_row["Aspect"]) != top_aspect:
                insights.append(
                    f"'{worst_rate_row['Aspect']}' has the highest dissatisfaction rate at "
                    f"{worst_rate_row['Negative_Pct']}% negative across {int(worst_rate_row['Mentions']):,} mentions."
                )

        by_pos = aspect_summary.sort_values("Positive_Pct", ascending=False)
        best_row = by_pos.iloc[0]
        insights.append(
            f"Core strength: '{best_row['Aspect']}' achieves {best_row['Positive_Pct']}% positive "
            f"sentiment across {int(best_row['Mentions']):,} mentions."
        )

        for _, row in by_neg_vol.head(3).iterrows():
            asp = str(row["Aspect"])
            rec = RECOMMENDATION_MAP.get(asp)
            if rec:
                neg_share = round(float(row["Negative"] / total_neg_mentions * 100), 1)
                recommendations.append(
                    f"[{asp} — {neg_share}% of negative aspect mentions] {rec}"
                )

    if topic_breakdown is not None and not topic_breakdown.empty:
        top_neg_topic = topic_breakdown.sort_values("Negative", ascending=False).iloc[0]
        insights.append(
            f"Topic modeling identifies '{top_neg_topic['Topic_Label']}' as the largest complaint cluster "
            f"({int(top_neg_topic['Negative']):,} negative reviews, {top_neg_topic['Negative_Pct']}% negative)."
        )

    if monthly_trends is not None and not monthly_trends.empty and "Spike_Alert" in monthly_trends.columns:
        spikes = monthly_trends[monthly_trends["Spike_Alert"]]
        if not spikes.empty:
            worst_spike = spikes.sort_values("Negative_Pct", ascending=False).iloc[0]
            insights.append(
                f"Trend anomaly detected: {len(spikes)} month(s) showed elevated negative feedback "
                f"(peak: {worst_spike['YearMonth']} at {worst_spike['Negative_Pct']}% negative, "
                f"z = {worst_spike['Neg_ZScore']})."
            )

    if stat_tests and "length_vs_sentiment" in stat_tests:
        ls = stat_tests["length_vs_sentiment"]
        sig_text = "statistically significant" if ls["significant_at_0_05"] else "not statistically significant"
        insights.append(
            f"Review behavior: Negative reviews have a median length of {ls['neg_median_words']} words vs "
            f"{ls['pos_median_words']} words for positive reviews (Mann-Whitney U, p = {ls['p_value']:.2e}, {sig_text})."
        )

    return {"insights": insights, "recommendations": recommendations}


def answer_natural_language_query(
    query: str,
    df: pd.DataFrame,
    aspect_mentions: Optional[pd.DataFrame] = None,
    max_examples: int = 5,
) -> Dict[str, Any]:
    """Answer user questions by retrieving matching reviews and computing grounded stats."""
    q = query.strip().lower()
    if not q:
        return {"summary": "Please enter a question about the customer reviews.", "stats": {}, "examples": []}

    # Detect sentiment filter intent
    sentiment_filter: Optional[str] = None
    if any(w in q for w in ("complaint", "complaints", "negative", "problem", "issue", "issues", "dislike", "worst", "bad", "unhappy")):
        sentiment_filter = "Negative"
    elif any(w in q for w in ("positive", "like", "love", "best", "strength", "happy", "praise")):
        sentiment_filter = "Positive"

    # Detect aspect intent
    matched_aspect: Optional[str] = None
    for aspect, keywords in ASPECT_LEXICON.items():
        if aspect.lower() in q or any(re.search(rf"\b{re.escape(k)}\b", q) for k in keywords):
            matched_aspect = aspect
            break

    # Extract content keywords from query
    stop = {
        "what", "are", "the", "biggest", "main", "most", "common", "about", "why",
        "customers", "customer", "reviews", "review", "feedback", "with", "for",
        "and", "or", "is", "in", "of", "to", "how", "many", "which", "show", "me",
        "complaints", "complaint", "issues", "problems", "positive", "negative",
    }
    query_terms = [t for t in re.findall(r"[a-zA-Z]{3,}", q) if t not in stop]

    subset = df.copy()
    if sentiment_filter and "Sentiment" in subset.columns:
        subset = subset[subset["Sentiment"] == sentiment_filter]

    if matched_aspect and aspect_mentions is not None and not aspect_mentions.empty:
        asp_ids = set(aspect_mentions.loc[aspect_mentions["Aspect"] == matched_aspect, "Id"])
        if "Id" in subset.columns and asp_ids:
            subset = subset[subset["Id"].isin(asp_ids)]
    elif query_terms:
        pattern = "|".join(re.escape(t) for t in query_terms)
        mask = subset["Full_Review"].str.contains(pattern, case=False, na=False)
        if mask.any():
            subset = subset[mask]

    n_matched = int(len(subset))
    total_base = max(int(len(df)), 1)
    share_pct = round(n_matched / total_base * 100, 2)

    if matched_aspect:
        summary = (
            f"Found {n_matched:,} matching reviews ({share_pct}% of dataset) "
            f"for aspect '{matched_aspect}'"
            + (f" filtered to {sentiment_filter} sentiment." if sentiment_filter else ".")
        )
    else:
        summary = (
            f"Found {n_matched:,} matching reviews ({share_pct}% of dataset)"
            + (f" with {sentiment_filter} sentiment" if sentiment_filter else "")
            + (f" matching terms: {', '.join(query_terms)}." if query_terms else ".")
        )

    examples_cols = [c for c in ("ProductId", "Score", "Sentiment", "Summary", "Text") if c in subset.columns]
    examples = subset[examples_cols].head(max_examples).to_dict(orient="records")

    return {
        "summary": summary,
        "matched_count": n_matched,
        "matched_pct": share_pct,
        "matched_aspect": matched_aspect,
        "sentiment_filter": sentiment_filter,
        "examples": examples,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without external dependencies."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in df.columns]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def build_markdown_report(
    overview: Dict[str, Any],
    grounded: Dict[str, List[str]],
    aspect_summary: pd.DataFrame,
    model_comparison: Optional[pd.DataFrame] = None,
    topic_summary: Optional[pd.DataFrame] = None,
) -> str:
    """Compile a downloadable Markdown executive report from computed pipeline results."""
    lines: List[str] = [
        "# InsightNLP Executive Analysis Report",
        "",
        "## 1. Dataset Overview",
        f"- **Total Reviews Analyzed:** {overview.get('total_reviews', 0):,}",
        f"- **Unique Products:** {overview.get('unique_products', 0):,}",
        f"- **Mean Star Rating:** {overview.get('mean_score', 'N/A')}",
        f"- **Median Review Length:** {overview.get('median_review_words', 'N/A')} words",
        "",
        "## 2. Key Statistical Insights",
    ]
    for item in grounded.get("insights", []):
        lines.append(f"- {item}")

    lines.extend(["", "## 3. Actionable Business Recommendations"])
    for rec in grounded.get("recommendations", []):
        lines.append(f"- {rec}")

    if aspect_summary is not None and not aspect_summary.empty:
        lines.extend(["", "## 4. Aspect-Based Sentiment Breakdown", "", _df_to_markdown(aspect_summary)])

    if topic_summary is not None and not topic_summary.empty:
        lines.extend(["", "## 5. Discovered Topics", "", _df_to_markdown(topic_summary)])

    if model_comparison is not None and not model_comparison.empty:
        lines.extend(["", "## 6. Sentiment Model Evaluation", "", _df_to_markdown(model_comparison)])

    return "\n".join(lines) + "\n"
