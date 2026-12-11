"""Unit and integration tests for InsightNLP modules."""

from __future__ import annotations

import pandas as pd

from src.aspect_analysis import (
    analyze_corpus_aspects,
    analyze_review_aspects,
    evaluate_aspect_extractor,
    score_clause_sentiment,
)
from src.data_loader import assign_sentiment, deduplicate_reviews, load_reviews_csv
from src.insights_generator import answer_natural_language_query, build_markdown_report, generate_grounded_insights
from src.preprocessing import TextPreprocessor
from src.sentiment_model import make_leakage_safe_split, train_and_compare_models
from src.statistical_analysis import (
    compute_monthly_trends,
    compute_product_complaints,
    compute_sentiment_overview,
    run_statistical_tests,
    wilson_confidence_interval,
)
from src.topic_modeling import TopicModeler, extract_tfidf_keywords


def test_assign_sentiment_mapping():
    assert assign_sentiment(1) == "Negative"
    assert assign_sentiment(2) == "Negative"
    assert assign_sentiment(3) == "Neutral"
    assert assign_sentiment(4) == "Positive"
    assert assign_sentiment(5) == "Positive"


def test_preprocessor_preserves_negations_and_cleans_html():
    prep = TextPreprocessor(preserve_negations=True, handle_emoticons=True, use_lemmatizer=False)
    raw = "The product was NOT good!! <br /> http://example.com :("
    out = prep.preprocess(raw, remove_stopwords=True)
    assert "not" in out
    assert "http" not in out
    assert "br" not in out
    assert "negative_emoji" in out


def test_deduplication_prevents_leakage(tmp_path):
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        {
            "Id": [1, 2, 3, 4],
            "ProductId": ["P1", "P2", "P1", "P3"],
            "Score": [5, 5, 1, 3],
            "Time": [1300000000, 1300000100, 1300000200, 1300000300],
            "Summary": ["Great", "Great", "Awful", "Okay"],
            "Text": [
                "Amazing coffee flavor!",
                "Amazing coffee flavor!",
                "Stale beans and broken box.",
                "Decent taste but overpriced.",
            ],
        }
    )
    df.to_csv(csv_path, index=False)
    loaded = load_reviews_csv(csv_path)
    assert len(loaded) == 4
    deduped = deduplicate_reviews(loaded)
    assert len(deduped) == 3


def test_aspect_analysis_handles_mixed_clauses():
    review = "The coffee flavor is amazing, but the shipping was slow and packaging arrived crushed."
    aspects = {item["aspect"]: item["sentiment"] for item in analyze_review_aspects(review)}
    assert aspects.get("Product Quality & Taste") == "Positive"
    assert aspects.get("Delivery & Shipping") == "Negative"
    assert aspects.get("Packaging & Condition") == "Negative"

    label, score = score_clause_sentiment("the product was not good at all")
    assert label == "Negative"
    assert score < 0


def test_aspect_evaluator_metrics():
    examples = [
        ("Great taste, slow delivery.", {"Product Quality & Taste": "Positive", "Delivery & Shipping": "Negative"}),
        ("Overpriced for a tiny box.", {"Price & Value": "Negative", "Packaging & Condition": "Negative"}),
    ]
    metrics = evaluate_aspect_extractor(examples)
    assert 0.0 <= metrics["aspect_f1"] <= 1.0
    assert metrics["aspect_f1"] > 0.7


def test_sentiment_pipeline_and_topic_modeling():
    rows = []
    pos_texts = [
        "delicious coffee rich smooth roast love it",
        "amazing chocolate snack fresh tasty great value",
        "fast prime delivery intact box great tea",
        "wonderful dog treats puppy loves fresh flavor",
    ]
    neg_texts = [
        "terrible bitter coffee stale beans awful taste",
        "broken box crushed cans leaked delivery late",
        "overpriced small bag stale snack waste money",
        "moldy dog treats sick dog never buy again",
    ]
    neu_texts = [
        "okay tea average taste nothing special",
        "decent coffee fine price box slightly dented",
        "mediocre snack alright texture fair value",
        "average dog food normal size standard shipping",
    ]
    for i in range(15):
        for txt in pos_texts:
            rows.append((f"{txt} sample {i}", "Positive", 5, "P_POS"))
        for txt in neg_texts:
            rows.append((f"{txt} sample {i}", "Negative", 1, "P_NEG"))
        for txt in neu_texts:
            rows.append((f"{txt} sample {i}", "Neutral", 3, "P_NEU"))

    df = pd.DataFrame(rows, columns=["Cleaned_Review", "Sentiment", "Score", "ProductId"])
    df["Full_Review"] = df["Cleaned_Review"]
    df["Id"] = range(1, len(df) + 1)
    df["Review_Length"] = df["Full_Review"].str.split().str.len()
    df["YearMonth"] = "2012-01"

    X_train, X_test, y_train, y_test = make_leakage_safe_split(df, test_size=0.25)
    models, evals, best_name = train_and_compare_models(X_train, X_test, y_train, y_test, max_features=1000)
    assert best_name in models
    assert len(evals) == 3
    assert all(r.accuracy > 0.6 for r in evals)

    nmf = TopicModeler(method="nmf", n_topics=3).fit(df["Cleaned_Review"])
    assigned = nmf.transform(df["Cleaned_Review"])
    assert len(assigned) == len(df)
    assert not extract_tfidf_keywords(df["Cleaned_Review"], top_n=5).empty

    mentions, summary = analyze_corpus_aspects(df)
    assert not mentions.empty and not summary.empty

    overview = compute_sentiment_overview(df)
    assert overview["total_reviews"] == len(df)
    pct, lo, hi = wilson_confidence_interval(30, 100)
    assert lo < pct < hi

    complaints = compute_product_complaints(df, min_reviews=5, top_n=5)
    assert not complaints.empty
    stat_res = run_statistical_tests(df, aspect_summary_df=summary)
    assert "length_vs_sentiment" in stat_res

    trends = compute_monthly_trends(df, min_monthly_reviews=5)
    assert not trends.empty

    grounded = generate_grounded_insights(overview, summary, stat_tests=stat_res)
    assert len(grounded["insights"]) >= 2

    qa = answer_natural_language_query("What are complaints about delivery?", df, aspect_mentions=mentions)
    assert "matched_count" in qa

    md_report = build_markdown_report(overview, grounded, summary)
    assert "# InsightNLP Executive Analysis Report" in md_report
    assert "Aspect-Based Sentiment Breakdown" in md_report
