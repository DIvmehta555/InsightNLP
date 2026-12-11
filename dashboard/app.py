"""InsightNLP Interactive Analytics Dashboard (Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

# Ensure repository root is importable when running `streamlit run dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.aspect_analysis import analyze_corpus_aspects, analyze_review_aspects
from src.data_loader import deduplicate_reviews, load_reviews_csv
from src.insights_generator import (
    answer_natural_language_query,
    build_markdown_report,
    generate_grounded_insights,
)
from src.preprocessing import TOPIC_EXTRA_STOPWORDS, TextPreprocessor
from src.sentiment_model import predict_sentiment_with_confidence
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


DATA_SAMPLE_PATH = ROOT_DIR / "data" / "processed" / "dashboard_sample.csv"
DEMO_SAMPLE_PATH = ROOT_DIR / "data" / "processed" / "demo_sample.csv"
ASPECT_SAMPLE_PATH = ROOT_DIR / "data" / "processed" / "aspect_mentions_sample.csv"
DEMO_ASPECT_PATH = ROOT_DIR / "data" / "processed" / "demo_aspect_mentions.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_sentiment_model.joblib"
MODEL_COMP_JSON = ROOT_DIR / "models" / "model_comparison.json"
TOP_FEATURES_JSON = ROOT_DIR / "models" / "top_sentiment_features.json"
TOPIC_COMP_CSV = ROOT_DIR / "reports" / "topic_model_comparison.csv"
SUMMARY_JSON = ROOT_DIR / "reports" / "pipeline_summary.json"
MONTHLY_TRENDS_CSV = ROOT_DIR / "reports" / "monthly_trends.csv"
PRODUCT_COMPLAINTS_CSV = ROOT_DIR / "reports" / "product_complaints.csv"


st.set_page_config(
    page_title="InsightNLP | Customer Feedback Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_precomputed_data():
    data_path = DATA_SAMPLE_PATH if DATA_SAMPLE_PATH.exists() else DEMO_SAMPLE_PATH
    aspect_path = ASPECT_SAMPLE_PATH if ASPECT_SAMPLE_PATH.exists() else DEMO_ASPECT_PATH
    df = pd.read_csv(data_path, low_memory=False)
    if "Review_Date" in df.columns:
        df["Review_Date"] = pd.to_datetime(df["Review_Date"], errors="coerce")
    mentions = pd.read_csv(aspect_path, low_memory=False) if aspect_path.exists() else pd.DataFrame()
    return df, mentions


@st.cache_resource(show_spinner=False)
def load_sentiment_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data(show_spinner=False)
def load_json_if_exists(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def make_wordcloud_figure(texts: pd.Series, title: str, colormap: str = "viridis"):
    combined = " ".join(texts.dropna().astype(str).tolist())
    if not combined.strip():
        return None
    wc = WordCloud(
        width=750,
        height=380,
        background_color="white",
        stopwords=TOPIC_EXTRA_STOPWORDS,
        colormap=colormap,
        max_words=100,
    ).generate(combined)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=8)
    plt.tight_layout()
    return fig


def summarize_aspects_from_mentions(mentions_df: pd.DataFrame) -> pd.DataFrame:
    if mentions_df.empty:
        return pd.DataFrame()
    ct = pd.crosstab(mentions_df["Aspect"], mentions_df["Aspect_Sentiment"])
    for col in ("Positive", "Neutral", "Negative"):
        if col not in ct.columns:
            ct[col] = 0
    ct["Mentions"] = ct[["Positive", "Neutral", "Negative"]].sum(axis=1)
    ct["Positive_Pct"] = (ct["Positive"] / ct["Mentions"] * 100).round(2)
    ct["Negative_Pct"] = (ct["Negative"] / ct["Mentions"] * 100).round(2)
    return (
        ct[["Mentions", "Positive", "Neutral", "Negative", "Positive_Pct", "Negative_Pct"]]
        .sort_values("Mentions", ascending=False)
        .reset_index()
    )


def main():
    st.title("InsightNLP: Unstructured Customer Feedback Analytics")
    st.caption(
        "End-to-end NLP platform turning raw Amazon product reviews into sentiment models, "
        "discovered topics, aspect-level diagnostics, statistical trends, and grounded recommendations."
    )

    # Sidebar: Source & Filters
    st.sidebar.header("1. Data Source")
    source_mode = st.sidebar.radio(
        "Choose dataset",
        ["Amazon Fine Food Reviews (Precomputed)", "Upload Custom Review CSV"],
    )

    model = load_sentiment_model()
    is_custom_upload = False

    if source_mode == "Amazon Fine Food Reviews (Precomputed)":
        if not DATA_SAMPLE_PATH.exists() and not DEMO_SAMPLE_PATH.exists():
            st.error(
                f"Precomputed dataset not found at `{DATA_SAMPLE_PATH}` or `{DEMO_SAMPLE_PATH}`. "
                "Run `python -m src.pipeline` first."
            )
            st.stop()
        df, mentions_df = load_precomputed_data()
    else:
        uploaded = st.sidebar.file_uploader("Upload CSV with customer reviews", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV file in the sidebar to analyze your own dataset.")
            st.stop()

        raw_preview = pd.read_csv(uploaded, nrows=5)
        cols = list(raw_preview.columns)
        text_col = st.sidebar.selectbox("Review Text Column", cols, index=0)
        score_options = ["(None - Predict with Trained Model)"] + cols
        score_col = st.sidebar.selectbox("Rating / Score Column", score_options, index=0)
        summary_options = ["(None)"] + cols
        summary_col = st.sidebar.selectbox("Review Summary/Title Column", summary_options, index=0)
        date_options = ["(None)"] + cols
        date_col = st.sidebar.selectbox("Timestamp / Date Column", date_options, index=0)
        prod_options = ["(None)"] + cols
        prod_col = st.sidebar.selectbox("Product ID Column", prod_options, index=0)
        max_upload_rows = st.sidebar.slider("Max rows to process", 500, 15000, 3000, step=500)

        uploaded.seek(0)
        mapping = {
            "text": text_col,
            "score": None if score_col.startswith("(") else score_col,
            "summary": None if summary_col.startswith("(") else summary_col,
            "time": None if date_col.startswith("(") else date_col,
            "product_id": None if prod_col.startswith("(") else prod_col,
        }
        with st.spinner("Cleaning, classifying sentiment, modeling topics, and extracting aspects..."):
            df = load_reviews_csv(uploaded, nrows=max_upload_rows, custom_mapping=mapping)
            df = deduplicate_reviews(df)
            prep = TextPreprocessor(preserve_negations=True, handle_emoticons=True, use_lemmatizer=True)
            df["Cleaned_Review"] = prep.preprocess_batch(df["Full_Review"], remove_stopwords=False)
            df["Processed_Review"] = prep.preprocess_batch(df["Full_Review"], remove_stopwords=True)
            if "Sentiment" not in df.columns and model is not None:
                preds = model.predict(df["Cleaned_Review"].tolist())
                df["Sentiment"] = preds
            elif "Sentiment" not in df.columns:
                df["Sentiment"] = "Neutral"
            if len(df) >= 20:
                tm = TopicModeler(method="nmf", n_topics=min(6, max(2, len(df) // 50))).fit(
                    df["Processed_Review"]
                )
                t_assign = tm.transform(df["Processed_Review"])
                df["Topic_ID"] = t_assign["Topic_ID"].values
                df["Topic_Label"] = t_assign["Topic_Label"].values
                df["Topic_Confidence"] = t_assign["Topic_Confidence"].values
            mentions_df, _ = analyze_corpus_aspects(df)
            is_custom_upload = True

    # Sidebar Filters
    st.sidebar.header("2. Interactive Filters")
    sentiment_options = ["Positive", "Neutral", "Negative"]
    selected_sentiments = st.sidebar.multiselect(
        "Sentiment",
        sentiment_options,
        default=sentiment_options,
    )
    filtered = df[df["Sentiment"].isin(selected_sentiments)].copy()

    if "Topic_Label" in filtered.columns:
        all_topics = sorted(filtered["Topic_Label"].dropna().unique().tolist())
        selected_topics = st.sidebar.multiselect("Topics", all_topics, default=all_topics)
        if selected_topics:
            filtered = filtered[filtered["Topic_Label"].isin(selected_topics)]

    if "Year" in filtered.columns and filtered["Year"].notna().any():
        years = sorted(filtered["Year"].dropna().astype(int).unique().tolist())
        if len(years) >= 2:
            yr_min, yr_max = st.sidebar.select_slider(
                "Review Year Range",
                options=years,
                value=(years[0], years[-1]),
            )
            filtered = filtered[(filtered["Year"] >= yr_min) & (filtered["Year"] <= yr_max)]

    product_query = st.sidebar.text_input("Filter ProductId (optional)").strip()
    if product_query and "ProductId" in filtered.columns:
        filtered = filtered[
            filtered["ProductId"].astype(str).str.contains(product_query, case=False, na=False)
        ]

    if filtered.empty:
        st.warning("No reviews match the current sidebar filters. Broaden your selection.")
        st.stop()

    # Align aspect mentions with filtered subset
    if not mentions_df.empty and "Id" in filtered.columns:
        filtered_ids = set(filtered["Id"])
        filtered_mentions = mentions_df[mentions_df["Id"].isin(filtered_ids)].copy()
    else:
        filtered_mentions = pd.DataFrame()

    aspect_summary = summarize_aspects_from_mentions(filtered_mentions)
    overview = compute_sentiment_overview(filtered)

    tab_overview, tab_models, tab_topics, tab_aspects, tab_insights = st.tabs(
        [
            "Overview & EDA",
            "Sentiment Models & Live Predictor",
            "Topics & Keywords",
            "Aspect-Based Sentiment",
            "Trends, Insights & Q&A",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Overview & EDA
    # ------------------------------------------------------------------
    with tab_overview:
        bd = overview["breakdown"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Filtered Reviews", f"{overview['total_reviews']:,}")
        c2.metric("Unique Products", f"{overview['unique_products']:,}")
        c3.metric(
            "Positive Rate",
            f"{bd['Positive']['pct']}%",
            f"95% CI: {bd['Positive']['ci_95_low']}–{bd['Positive']['ci_95_high']}%",
        )
        c4.metric(
            "Negative Rate",
            f"{bd['Negative']['pct']}%",
            f"95% CI: {bd['Negative']['ci_95_low']}–{bd['Negative']['ci_95_high']}%",
        )
        c5.metric(
            "Mean Star Rating",
            f"{overview['mean_score']}" if overview["mean_score"] is not None else "N/A",
            f"Median {overview['median_review_words']} words",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            sent_counts = (
                filtered["Sentiment"]
                .value_counts()
                .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
                .reset_index()
            )
            sent_counts.columns = ["Sentiment", "Count"]
            fig_sent = px.bar(
                sent_counts,
                x="Sentiment",
                y="Count",
                color="Sentiment",
                color_discrete_map={"Positive": "#2ca02c", "Neutral": "#ff9800", "Negative": "#d62728"},
                title="Sentiment Class Distribution",
            )
            st.plotly_chart(fig_sent, width="stretch")

        with col_b:
            if "Score" in filtered.columns and filtered["Score"].notna().any():
                score_counts = filtered["Score"].value_counts().sort_index().reset_index()
                score_counts.columns = ["Star Rating", "Count"]
                fig_score = px.bar(
                    score_counts,
                    x="Star Rating",
                    y="Count",
                    color="Star Rating",
                    title="Star Rating Distribution (1–5)",
                )
                st.plotly_chart(fig_score, width="stretch")

        if "Review_Length" in filtered.columns:
            capped = filtered[filtered["Review_Length"] <= 300]
            fig_len = px.histogram(
                capped,
                x="Review_Length",
                color="Sentiment",
                nbins=45,
                barmode="overlay",
                opacity=0.6,
                color_discrete_map={"Positive": "#2ca02c", "Neutral": "#ff9800", "Negative": "#d62728"},
                title="Review Word-Length Distribution by Sentiment (<= 300 words)",
            )
            st.plotly_chart(fig_len, width="stretch")

        with st.expander("Preview Filtered Reviews"):
            preview_cols = [c for c in ("ProductId", "Score", "Sentiment", "Topic_Label", "Summary", "Text") if c in filtered.columns]
            st.dataframe(filtered[preview_cols].head(50), width="stretch")

    # ------------------------------------------------------------------
    # TAB 2: Sentiment Models & Live Predictor
    # ------------------------------------------------------------------
    with tab_models:
        st.subheader("Model Benchmark (Leakage-Safe Deduplicated Holdout Split)")
        comp_payload = load_json_if_exists(MODEL_COMP_JSON)
        if comp_payload:
            results = comp_payload["results"]
            summary_df = pd.DataFrame(
                [
                    {k: v for k, v in r.items() if k not in ("confusion_matrix", "per_class_report")}
                    for r in results
                ]
            )
            st.dataframe(summary_df, width="stretch")

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                melted = summary_df.melt(
                    id_vars="Model",
                    value_vars=["Accuracy", "Macro_F1", "Weighted_F1"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_m = px.bar(
                    melted,
                    x="Model",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    range_y=[0, 1.05],
                    title="Classifier Comparison",
                )
                st.plotly_chart(fig_m, width="stretch")

            with col_m2:
                model_names = [r["Model"] for r in results]
                chosen_model_name = st.selectbox("Inspect Confusion Matrix", model_names)
                chosen_res = next(r for r in results if r["Model"] == chosen_model_name)
                cm = np.array(chosen_res["confusion_matrix"])
                labels = comp_payload.get("labels", ["Negative", "Neutral", "Positive"])
                fig_cm = px.imshow(
                    cm,
                    x=labels,
                    y=labels,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels={"x": "Predicted", "y": "Actual"},
                    title=f"Confusion Matrix — {chosen_model_name}",
                )
                st.plotly_chart(fig_cm, width="stretch")

        top_feats = load_json_if_exists(TOP_FEATURES_JSON)
        if top_feats:
            with st.expander("Top Predictive N-Grams Learned by Best Model"):
                cols_f = st.columns(len(top_feats))
                for idx, (cls_name, pairs) in enumerate(top_feats.items()):
                    with cols_f[idx]:
                        st.markdown(f"**{cls_name}**")
                        st.dataframe(
                            pd.DataFrame(pairs, columns=["Feature", "Weight"]),
                            width="stretch",
                            hide_index=True,
                        )

        st.divider()
        st.subheader("Live Review Analyzer (Sentiment + Aspect Breakdown)")
        sample_choice = st.selectbox(
            "Try an example or type your own review below:",
            [
                "Custom input...",
                "The coffee tastes rich and smooth, but the box arrived crushed and shipping was very slow.",
                "Best dark chocolate snack I have bought on Amazon! Great price and fast Prime delivery.",
                "Cookies were completely stale and seller never responded to my refund request.",
            ],
        )
        default_text = "" if sample_choice == "Custom input..." else sample_choice
        user_review = st.text_area("Enter customer review text:", value=default_text, height=110)

        if st.button("Analyze Review", type="primary") and user_review.strip():
            prep = TextPreprocessor(preserve_negations=True, handle_emoticons=True, use_lemmatizer=True)
            cleaned = prep.preprocess(user_review, remove_stopwords=False)
            if model is not None:
                pred_info = predict_sentiment_with_confidence(model, [cleaned])[0]
                st.success(
                    f"**Predicted Sentiment:** {pred_info['sentiment']} "
                    f"(Confidence: {pred_info['confidence']:.1%}, Model: {pred_info['model_type']})"
                )
                prob_df = pd.DataFrame(
                    list(pred_info["probabilities"].items()), columns=["Sentiment", "Probability"]
                )
                st.bar_chart(prob_df.set_index("Sentiment"))
                pred_label = pred_info["sentiment"]
            else:
                pred_label = None
                st.warning("Trained sentiment model file not found; showing aspect analysis only.")

            asp_items = analyze_review_aspects(user_review, fallback_sentiment=pred_label)
            if asp_items:
                st.markdown("**Detected Aspect-Level Sentiment:**")
                st.dataframe(pd.DataFrame(asp_items), width="stretch", hide_index=True)
            else:
                st.info("No specific product/service aspects detected in this review.")

    # ------------------------------------------------------------------
    # TAB 3: Topics & Keywords
    # ------------------------------------------------------------------
    with tab_topics:
        if TOPIC_COMP_CSV.exists() and not is_custom_upload:
            st.subheader("Topic Model Evaluation (NMF vs LDA Coherence)")
            t_comp = pd.read_csv(TOPIC_COMP_CSV)
            st.dataframe(t_comp, width="stretch", hide_index=True)

        if "Topic_Label" in filtered.columns:
            t_break = topic_sentiment_breakdown(filtered)
            st.subheader("Discovered Topics & Sentiment Breakdown")
            st.dataframe(t_break, width="stretch", hide_index=True)

            fig_t = px.bar(
                t_break.sort_values("Total", ascending=True),
                y="Topic_Label",
                x=["Positive", "Neutral", "Negative"],
                orientation="h",
                color_discrete_map={"Positive": "#2ca02c", "Neutral": "#ff9800", "Negative": "#d62728"},
                title="Topic Volume & Sentiment Composition",
            )
            st.plotly_chart(fig_t, width="stretch")

        st.subheader("Top TF-IDF Keywords & Word Clouds")
        text_source_col = "Processed_Review" if "Processed_Review" in filtered.columns else "Cleaned_Review"
        kw_col1, kw_col2 = st.columns(2)
        with kw_col1:
            neg_df = filtered[filtered["Sentiment"] == "Negative"]
            st.markdown("**Top Keywords in Negative Feedback**")
            if not neg_df.empty:
                st.dataframe(
                    extract_tfidf_keywords(neg_df[text_source_col], top_n=15),
                    width="stretch",
                    hide_index=True,
                )
                fig_wc_neg = make_wordcloud_figure(neg_df[text_source_col], "Negative Feedback WordCloud", "Reds")
                if fig_wc_neg:
                    st.pyplot(fig_wc_neg)
            else:
                st.info("No negative reviews in current filter.")

        with kw_col2:
            pos_df = filtered[filtered["Sentiment"] == "Positive"]
            st.markdown("**Top Keywords in Positive Feedback**")
            if not pos_df.empty:
                st.dataframe(
                    extract_tfidf_keywords(pos_df[text_source_col], top_n=15),
                    width="stretch",
                    hide_index=True,
                )
                fig_wc_pos = make_wordcloud_figure(pos_df[text_source_col], "Positive Feedback WordCloud", "Greens")
                if fig_wc_pos:
                    st.pyplot(fig_wc_pos)
            else:
                st.info("No positive reviews in current filter.")

    # ------------------------------------------------------------------
    # TAB 4: Aspect-Based Sentiment
    # ------------------------------------------------------------------
    with tab_aspects:
        st.subheader("Aspect-Level Sentiment Diagnostics")
        if aspect_summary.empty:
            st.info("No aspect mentions found for the current filter.")
        else:
            st.dataframe(aspect_summary, width="stretch", hide_index=True)

            col_a1, col_a2 = st.columns(2)
            with col_a1:
                fig_asp = px.bar(
                    aspect_summary.sort_values("Mentions", ascending=True),
                    y="Aspect",
                    x=["Positive", "Neutral", "Negative"],
                    orientation="h",
                    color_discrete_map={"Positive": "#2ca02c", "Neutral": "#ff9800", "Negative": "#d62728"},
                    title="Aspect Mention Volume by Sentiment",
                )
                st.plotly_chart(fig_asp, width="stretch")

            with col_a2:
                fig_neg_rate = px.bar(
                    aspect_summary.sort_values("Negative_Pct", ascending=True),
                    y="Aspect",
                    x="Negative_Pct",
                    orientation="h",
                    color="Negative_Pct",
                    color_continuous_scale="Reds",
                    title="Negative Sentiment Rate (%) per Aspect",
                )
                st.plotly_chart(fig_neg_rate, width="stretch")

            st.subheader("Inspect Clause-Level Aspect Evidence")
            asp_choice = st.selectbox("Aspect", aspect_summary["Aspect"].tolist())
            asp_sent_choice = st.multiselect(
                "Aspect Sentiment",
                ["Negative", "Neutral", "Positive"],
                default=["Negative"],
            )
            ev = filtered_mentions[
                (filtered_mentions["Aspect"] == asp_choice)
                & (filtered_mentions["Aspect_Sentiment"].isin(asp_sent_choice))
            ]
            st.dataframe(
                ev[["ProductId", "Aspect", "Aspect_Sentiment", "Aspect_Score", "Evidence_Clause"]].head(40),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 5: Trends, Insights & Q&A
    # ------------------------------------------------------------------
    with tab_insights:
        if not is_custom_upload and MONTHLY_TRENDS_CSV.exists():
            monthly_trends = pd.read_csv(MONTHLY_TRENDS_CSV)
        else:
            monthly_trends = compute_monthly_trends(filtered, min_monthly_reviews=10)

        if not is_custom_upload and PRODUCT_COMPLAINTS_CSV.exists() and not product_query:
            product_complaints = pd.read_csv(PRODUCT_COMPLAINTS_CSV)
        else:
            product_complaints = compute_product_complaints(filtered, min_reviews=5, top_n=15)

        stat_tests = run_statistical_tests(filtered, aspect_summary_df=aspect_summary)
        topic_sent_df = topic_sentiment_breakdown(filtered) if "Topic_Label" in filtered.columns else None
        grounded = generate_grounded_insights(
            overview=overview,
            aspect_summary=aspect_summary,
            topic_breakdown=topic_sent_df,
            monthly_trends=monthly_trends,
            stat_tests=stat_tests,
        )

        st.subheader("Automated Evidence-Based Insights & Recommendations")
        col_i1, col_i2 = st.columns(2)
        with col_i1:
            st.markdown("**Key Findings (Data-Grounded)**")
            for ins in grounded["insights"]:
                st.info(ins)
        with col_i2:
            st.markdown("**Recommended Actions**")
            for rec in grounded["recommendations"]:
                st.warning(rec)

        st.divider()
        st.subheader("Monthly Sentiment Trends & Spike Detection")
        if not monthly_trends.empty:
            fig_tr = go.Figure()
            fig_tr.add_trace(
                go.Scatter(
                    x=monthly_trends["YearMonth"],
                    y=monthly_trends["Negative_Pct"],
                    mode="lines+markers",
                    name="Negative %",
                    line=dict(color="#d62728"),
                )
            )
            spikes = monthly_trends[monthly_trends["Spike_Alert"]]
            if not spikes.empty:
                fig_tr.add_trace(
                    go.Scatter(
                        x=spikes["YearMonth"],
                        y=spikes["Negative_Pct"],
                        mode="markers",
                        name="Spike Alert (z >= 1.8)",
                        marker=dict(color="#7f0000", size=12, symbol="diamond"),
                    )
                )
            fig_tr.update_layout(
                title="Monthly Negative Sentiment Share (%)",
                xaxis_title="Month",
                yaxis_title="Negative %",
            )
            st.plotly_chart(fig_tr, width="stretch")
        else:
            st.info("Not enough monthly volume in current selection for trend analysis.")

        col_p, col_s = st.columns(2)
        with col_p:
            st.subheader("Top Complaint Hotspots (Wilson Lower Bound)")
            if not product_complaints.empty:
                st.dataframe(product_complaints, width="stretch", hide_index=True)
            else:
                st.info("Not enough reviews per product to rank complaint hotspots.")
        with col_s:
            st.subheader("Statistical Hypothesis Tests")
            if stat_tests:
                for key, res in stat_tests.items():
                    st.json(res)
            else:
                st.info("Insufficient sample size for statistical tests.")

        st.divider()
        st.subheader("Ask InsightNLP (Natural Language Querying)")
        nl_query = st.text_input(
            "Ask a question grounded in the reviews:",
            value="What are the biggest complaints about packaging?",
        )
        if nl_query.strip():
            qa = answer_natural_language_query(nl_query, filtered, aspect_mentions=filtered_mentions)
            st.write(qa["summary"])
            if qa["examples"]:
                st.dataframe(pd.DataFrame(qa["examples"]), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Download Reports")
        comp_df = None
        comp_payload = load_json_if_exists(MODEL_COMP_JSON)
        if comp_payload:
            comp_df = pd.DataFrame(
                [
                    {k: v for k, v in r.items() if k not in ("confusion_matrix", "per_class_report")}
                    for r in comp_payload["results"]
                ]
            )
        report_md = build_markdown_report(
            overview=overview,
            grounded=grounded,
            aspect_summary=aspect_summary,
            model_comparison=comp_df,
            topic_summary=topic_sent_df,
        )
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Executive Report (Markdown)",
                data=report_md,
                file_name="insightnlp_executive_report.md",
                mime="text/markdown",
            )
        with dl2:
            st.download_button(
                "Download Filtered Dataset (CSV)",
                data=filtered.to_csv(index=False),
                file_name="insightnlp_filtered_reviews.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
