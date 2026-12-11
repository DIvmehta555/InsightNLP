"""End-to-end InsightNLP training, evaluation, analytics, and report generation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.aspect_analysis import (
    analyze_corpus_aspects,
    evaluate_aspect_extractor,
)
from src.data_loader import (
    deduplicate_reviews,
    inspect_data_quality,
    load_reviews_csv,
)
from src.insights_generator import (
    build_markdown_report,
    generate_grounded_insights,
)
from src.preprocessing import (
    TOPIC_EXTRA_STOPWORDS,
    TextPreprocessor,
    ensure_nltk_resources,
)
from src.sentiment_model import (
    extract_top_sentiment_features,
    make_leakage_safe_split,
    save_model_artifacts,
    train_and_compare_models,
)
from src.statistical_analysis import (
    compute_monthly_trends,
    compute_product_complaints,
    compute_sentiment_overview,
    run_statistical_tests,
)
from src.topic_modeling import (
    TopicModeler,
    extract_tfidf_keywords,
    topic_sentiment_breakdown,
)


ASPECT_BENCHMARK_SET: List[Tuple[str, Dict[str, str]]] = [
    (
        "The coffee tastes rich and delicious, but the shipping was terribly slow.",
        {"Product Quality & Taste": "Positive", "Delivery & Shipping": "Negative"},
    ),
    (
        "Box arrived completely crushed and two cans leaked everywhere!",
        {"Packaging & Condition": "Negative"},
    ),
    (
        "Great value for the price and arrived fast with Prime.",
        {"Price & Value": "Positive", "Delivery & Shipping": "Positive"},
    ),
    (
        "Customer service refunded my order promptly, though the cookies were stale.",
        {"Customer Service": "Positive", "Product Quality & Taste": "Negative"},
    ),
    (
        "Too expensive for such a small bag, not worth the money.",
        {"Price & Value": "Negative", "Packaging & Condition": "Negative"},
    ),
    (
        "Easy to brew and the flavor is amazing, my whole family loves it.",
        {"Usability & Performance": "Positive", "Product Quality & Taste": "Positive"},
    ),
    (
        "Packaging was intact and sealed nicely, however the tea tasted bitter.",
        {"Packaging & Condition": "Positive", "Product Quality & Taste": "Negative"},
    ),
    (
        "Seller never responded to my refund request and delivery was delayed by a week.",
        {"Customer Service": "Negative", "Delivery & Shipping": "Negative"},
    ),
]


def _save_eda_and_eval_plots(
    df: pd.DataFrame,
    eval_results: list,
    best_name: str,
    aspect_summary: pd.DataFrame,
    monthly_trends: pd.DataFrame,
    reports_dir: Path,
) -> None:
    """Generate publication-ready EDA and evaluation figures into reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Rating and Sentiment Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if "Score" in df.columns:
        sns.countplot(data=df, x="Score", hue="Score", palette="viridis", legend=False, ax=axes[0])
        axes[0].set_title("Amazon Review Rating Distribution")
        axes[0].set_xlabel("Star Rating (1-5)")
        axes[0].set_ylabel("Number of Reviews")

    sns.countplot(
        data=df,
        x="Sentiment",
        order=["Negative", "Neutral", "Positive"],
        hue="Sentiment",
        hue_order=["Negative", "Neutral", "Positive"],
        palette={"Negative": "#d9534f", "Neutral": "#f0ad4e", "Positive": "#5cb85c"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Proxy Sentiment Class Distribution")
    axes[1].set_xlabel("Sentiment Class")
    axes[1].set_ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(reports_dir / "rating_and_sentiment_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Model Comparison & Best Model Confusion Matrix
    comp_df = pd.DataFrame([r.to_summary_dict() for r in eval_results])
    best_res = next(r for r in eval_results if r.model_name == best_name)
    cm = np.array(best_res.confusion_matrix)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    melted = comp_df.melt(id_vars="Model", value_vars=["Accuracy", "Macro_F1", "Weighted_F1"])
    sns.barplot(data=melted, x="Model", y="value", hue="variable", ax=axes[0])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Sentiment Model Comparison")
    axes[0].set_ylabel("Score")
    axes[0].tick_params(axis="x", rotation=15)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Neutral", "Positive"],
        yticklabels=["Negative", "Neutral", "Positive"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix ({best_name})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(reports_dir / "model_evaluation.png", dpi=150)
    plt.close(fig)

    # 3. Aspect Sentiment Breakdown
    if not aspect_summary.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_df = aspect_summary.sort_values("Mentions", ascending=True)
        ax.barh(plot_df["Aspect"], plot_df["Positive"], color="#5cb85c", label="Positive")
        ax.barh(
            plot_df["Aspect"],
            plot_df["Neutral"],
            left=plot_df["Positive"],
            color="#f0ad4e",
            label="Neutral",
        )
        ax.barh(
            plot_df["Aspect"],
            plot_df["Negative"],
            left=plot_df["Positive"] + plot_df["Neutral"],
            color="#d9534f",
            label="Negative",
        )
        ax.set_title("Aspect-Based Sentiment Breakdown")
        ax.set_xlabel("Mention Count")
        ax.legend()
        plt.tight_layout()
        plt.savefig(reports_dir / "aspect_sentiment_breakdown.png", dpi=150)
        plt.close(fig)

    # 4. Monthly Negative Sentiment Trend
    if not monthly_trends.empty and len(monthly_trends) >= 3:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(
            monthly_trends["YearMonth"],
            monthly_trends["Negative_Pct"],
            marker="o",
            linewidth=1.8,
            color="#d9534f",
            label="Negative %",
        )
        spikes = monthly_trends[monthly_trends["Spike_Alert"]]
        if not spikes.empty:
            ax.scatter(
                spikes["YearMonth"],
                spikes["Negative_Pct"],
                color="#900C3F",
                s=80,
                zorder=5,
                label="Spike Alert (z >= 1.8)",
            )
        step = max(1, len(monthly_trends) // 12)
        ax.set_xticks(monthly_trends["YearMonth"].iloc[::step])
        ax.tick_params(axis="x", rotation=35)
        ax.set_title("Monthly Negative Sentiment Trend")
        ax.set_ylabel("Negative Review Share (%)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(reports_dir / "monthly_sentiment_trend.png", dpi=150)
        plt.close(fig)


def run_full_pipeline(
    raw_csv_path: str | Path = "data/raw/Reviews.csv",
    processed_dir: str | Path = "data/processed",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    max_rows: Optional[int] = None,
    analytics_sample_size: int = 50000,
    n_topics: int = 8,
) -> Dict[str, Any]:
    """Run the complete InsightNLP pipeline and persist artifacts for notebooks and dashboard."""
    raw_csv_path = Path(raw_csv_path)
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)

    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ensure_nltk_resources(download_if_missing=False)

    print(f"[1/7] Loading dataset from {raw_csv_path} ...", flush=True)
    raw_df = load_reviews_csv(raw_csv_path, nrows=max_rows)
    quality = inspect_data_quality(raw_df)
    quality["missing_table"].to_csv(reports_dir / "data_quality_missing.csv", index=False)

    print(f"[2/7] Deduplicating & preprocessing {len(raw_df):,} reviews ...", flush=True)
    df = deduplicate_reviews(raw_df)
    preprocessor = TextPreprocessor(preserve_negations=True, handle_emoticons=True, use_lemmatizer=True)
    df["Cleaned_Review"] = preprocessor.preprocess_batch(df["Full_Review"], remove_stopwords=False)
    df["Processed_Review"] = preprocessor.preprocess_batch(df["Full_Review"], remove_stopwords=True)
    df = df[df["Cleaned_Review"].str.strip() != ""].reset_index(drop=True)

    cols_to_save = [
        c
        for c in (
            "Id", "ProductId", "UserId", "Score", "Review_Date", "Year", "Month", "YearMonth",
            "Review_Length", "Helpfulness_Ratio", "Sentiment", "Summary", "Text",
            "Full_Review", "Cleaned_Review", "Processed_Review",
        )
        if c in df.columns
    ]
    df[cols_to_save].to_csv(processed_dir / "cleaned_reviews.csv", index=False)

    # Save a lightweight stratified sample for instant Streamlit loading / demo
    sample_n = min(analytics_sample_size, len(df))
    if sample_n < len(df):
        from sklearn.model_selection import train_test_split

        analytics_df, _ = train_test_split(
            df,
            train_size=sample_n,
            stratify=df["Sentiment"],
            random_state=42,
        )
        analytics_df = analytics_df.reset_index(drop=True)
    else:
        analytics_df = df.copy()

    print(f"[3/7] Training & comparing sentiment models (n={len(df):,}, leakage-safe split) ...", flush=True)
    X_train, X_test, y_train, y_test = make_leakage_safe_split(
        df, text_col="Cleaned_Review", label_col="Sentiment", test_size=0.2, random_state=42
    )
    fitted_models, eval_results, best_name = train_and_compare_models(
        X_train, X_test, y_train, y_test, max_features=35000
    )
    best_model = fitted_models[best_name]
    save_model_artifacts(best_model, best_name, eval_results, models_dir=models_dir, reports_dir=reports_dir)

    top_features = extract_top_sentiment_features(best_model, top_n=15)
    (models_dir / "top_sentiment_features.json").write_text(
        json.dumps(top_features, indent=2), encoding="utf-8"
    )

    print(f"[4/7] Fitting NMF & LDA topic models on analytics subset (n={len(analytics_df):,}) ...", flush=True)
    topic_docs = analytics_df["Processed_Review"].fillna(analytics_df["Cleaned_Review"])
    nmf_model = TopicModeler(method="nmf", n_topics=n_topics).fit(topic_docs)
    lda_model = TopicModeler(method="lda", n_topics=n_topics).fit(topic_docs)

    topic_assignments = nmf_model.transform(topic_docs)
    analytics_df["Topic_ID"] = topic_assignments["Topic_ID"].values
    analytics_df["Topic_Label"] = topic_assignments["Topic_Label"].values
    analytics_df["Topic_Confidence"] = topic_assignments["Topic_Confidence"].values

    topics_df = nmf_model.get_topics_dataframe()
    topics_df.to_csv(reports_dir / "nmf_topics.csv", index=False)
    lda_model.get_topics_dataframe().to_csv(reports_dir / "lda_topics.csv", index=False)

    topic_comp = pd.DataFrame(
        [
            {
                "Method": "NMF (TF-IDF)",
                "N_Topics": n_topics,
                "UMass_Coherence": nmf_model.coherence_umass_,
                "NPMI_Coherence": nmf_model.coherence_npmi_,
            },
            {
                "Method": "LDA (Count)",
                "N_Topics": n_topics,
                "UMass_Coherence": lda_model.coherence_umass_,
                "NPMI_Coherence": lda_model.coherence_npmi_,
            },
        ]
    )
    topic_comp.to_csv(reports_dir / "topic_model_comparison.csv", index=False)

    topic_sent_df = topic_sentiment_breakdown(analytics_df)
    topic_sent_df.to_csv(reports_dir / "topic_sentiment_breakdown.csv", index=False)

    # Extract TF-IDF keywords for Negative and Positive feedback
    neg_kw = extract_tfidf_keywords(
        analytics_df.loc[analytics_df["Sentiment"] == "Negative", "Processed_Review"], top_n=25
    )
    pos_kw = extract_tfidf_keywords(
        analytics_df.loc[analytics_df["Sentiment"] == "Positive", "Processed_Review"], top_n=25
    )
    neg_kw.to_csv(reports_dir / "negative_keywords.csv", index=False)
    pos_kw.to_csv(reports_dir / "positive_keywords.csv", index=False)

    print("[5/7] Running Aspect-Based Sentiment Analysis & benchmark evaluation ...", flush=True)
    aspect_mentions, aspect_summary = analyze_corpus_aspects(analytics_df)
    aspect_eval = evaluate_aspect_extractor(ASPECT_BENCHMARK_SET)
    aspect_summary.to_csv(reports_dir / "aspect_summary.csv", index=False)
    aspect_mentions.to_csv(processed_dir / "aspect_mentions_sample.csv", index=False)
    (models_dir / "aspect_eval.json").write_text(json.dumps(aspect_eval, indent=2), encoding="utf-8")

    # Save enriched analytics sample for instant dashboard startup
    analytics_df[
        [
            c
            for c in cols_to_save + ["Topic_ID", "Topic_Label", "Topic_Confidence"]
            if c in analytics_df.columns
        ]
    ].to_csv(processed_dir / "dashboard_sample.csv", index=False)

    print("[6/7] Running statistical trend, product complaint & hypothesis tests ...", flush=True)
    overview = compute_sentiment_overview(df)
    monthly_trends = compute_monthly_trends(df, min_monthly_reviews=30)
    product_complaints = compute_product_complaints(df, min_reviews=20, top_n=20)
    stat_tests = run_statistical_tests(df, aspect_summary_df=aspect_summary)

    monthly_trends.to_csv(reports_dir / "monthly_trends.csv", index=False)
    product_complaints.to_csv(reports_dir / "product_complaints.csv", index=False)

    grounded = generate_grounded_insights(
        overview=overview,
        aspect_summary=aspect_summary,
        topic_breakdown=topic_sent_df,
        monthly_trends=monthly_trends,
        stat_tests=stat_tests,
    )

    comp_table = pd.DataFrame([r.to_summary_dict() for r in eval_results])
    report_md = build_markdown_report(
        overview=overview,
        grounded=grounded,
        aspect_summary=aspect_summary,
        model_comparison=comp_table,
        topic_summary=topics_df,
    )
    (reports_dir / "executive_insights_report.md").write_text(report_md, encoding="utf-8")

    print("[7/7] Saving EDA & evaluation plots and metadata summary ...")
    _save_eda_and_eval_plots(
        df=df,
        eval_results=eval_results,
        best_name=best_name,
        aspect_summary=aspect_summary,
        monthly_trends=monthly_trends,
        reports_dir=reports_dir,
    )

    metadata = {
        "raw_rows": quality["n_rows"],
        "deduplicated_rows": int(len(df)),
        "duplicate_rows_raw": quality["duplicate_rows"],
        "duplicate_texts_raw": quality["duplicate_texts"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_sentiment_model": best_name,
        "overview": overview,
        "stat_tests": stat_tests,
        "aspect_eval": aspect_eval,
        "grounded": grounded,
    }
    (reports_dir / "pipeline_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("InsightNLP pipeline completed successfully!")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the InsightNLP end-to-end pipeline.")
    parser.add_argument("--raw-csv", default="data/raw/Reviews.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--analytics-sample", type=int, default=50000)
    parser.add_argument("--topics", type=int, default=8)
    args = parser.parse_args()

    run_full_pipeline(
        raw_csv_path=args.raw_csv,
        max_rows=args.max_rows,
        analytics_sample_size=args.analytics_sample,
        n_topics=args.topics,
    )
