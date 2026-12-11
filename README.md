# InsightNLP — NLP-Based Insights from Unstructured Customer Data

**InsightNLP** is an end-to-end NLP analytics platform that converts large-scale unstructured customer reviews into sentiment predictions, discovered discussion topics, clause-level aspect diagnostics, statistical trend tests, and data-grounded business recommendations.

Built on the **Amazon Fine Food Reviews** dataset (568,454 raw reviews; 394,662 deduplicated unique reviews across 67,694 products) and extensible to any custom review CSV via the interactive Streamlit dashboard.

---

## Key Capabilities

1. **Leakage-Safe Data Ingestion & Quality Profiling** (`src/data_loader.py`)
   - Validates schemas, parses Unix/ISO timestamps, maps flexible CSV columns, and audits missing values and cross-SKU duplicates.
   - Deduplicates reviews on normalized `Full_Review` (`Summary + Text`) prior to train/test splitting so repeated reviews across product variants do not leak across splits.
2. **Negation-Aware NLP Preprocessing** (`src/preprocessing.py`)
   - Unescapes HTML entities, removes HTML tags and URLs, normalizes sentiment emoticons, preserves negation cues (`not`, `never`, `no`, `didn't`, `without`, etc.), and applies cached WordNet lemmatization.
3. **Sentiment Classification & Model Comparison** (`src/sentiment_model.py`, `src/distilbert_benchmark.py`)
   - Benchmarks **Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM** using shared TF-IDF unigrams + bigrams on a stratified 80/20 holdout split.
   - Includes an optional DistilBERT evaluation helper (`src/distilbert_benchmark.py`) for comparing transformer inference against classical linear baselines.
4. **Topic Modeling & Keyword Extraction** (`src/topic_modeling.py`)
   - Compares **NMF (TF-IDF)** and **LDA (Count Vectorizer)** using **UMass** and **NPMI** topic coherence, assigns dominant topics with confidence scores, and extracts class-specific TF-IDF keywords.
5. **Clause-Level Aspect-Based Sentiment Analysis (ABSA)** (`src/aspect_analysis.py`)
   - Segments mixed-sentiment reviews on punctuation and contrast conjunctions (`but`, `however`, `although`, `yet`) to score individual product/service aspects (`Product Quality & Taste`, `Packaging & Condition`, `Delivery & Shipping`, `Price & Value`, `Customer Service`, `Usability & Performance`).
6. **Statistical Analytics, Grounded Insights & Interactive Dashboard** (`src/statistical_analysis.py`, `src/insights_generator.py`, `dashboard/app.py`)
   - Computes 95% Wilson confidence intervals, monthly negative-sentiment z-score spike alerts, Wilson lower-bound product complaint rankings, Mann-Whitney U / Spearman / Chi-Square tests, natural-language evidence querying (*Ask InsightNLP*), and downloadable Markdown/CSV reports.

---

## Experimental Results (Amazon Fine Food Reviews)

### Dataset & Class Distribution
- **Raw reviews:** 568,454 (Oct 1999 – Oct 2012)
- **Deduplicated unique reviews:** 394,662 across 67,694 products (mean rating: **4.179**, median length: **57.0 words**)
- **Proxy Sentiment Distribution** (`1–2 → Negative`, `3 → Neutral`, `4–5 → Positive`):
  - Positive: **77.94%** (307,584; 95% CI: 77.81%–78.07%)
  - Negative: **14.51%** (57,265; 95% CI: 14.40%–14.62%)
  - Neutral: **7.55%** (29,813; 95% CI: 7.47%–7.64%)

### Sentiment Model Comparison (Deduplicated 80/20 Holdout Split)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.8663 | 0.7355 | 0.5912 | 0.6274 | 0.8455 |
| Logistic Regression (`balanced`) | 0.8528 | 0.6826 | 0.7601 | 0.7083 | 0.8681 |
| **Linear SVM (`balanced`)** | **0.8803** | **0.7087** | **0.7361** | **0.7213** | **0.8841** |

*Takeaway:* Class-balanced Linear SVM achieves the strongest overall Accuracy (**88.03%**) and Macro F1 (**0.7213**), outperforming Naive Bayes on minority `Negative` and `Neutral` recall.

### Topic Modeling Coherence (50,000-Review Stratified Subset, 8 Topics)

| Method | N Topics | UMass Coherence | NPMI Coherence |
| --- | ---: | ---: | ---: |
| **NMF (TF-IDF)** | 8 | -2.2431 | **0.2304** |
| LDA (Count) | 8 | -2.1982 | 0.1157 |

### Aspect-Based Sentiment Summary (50,000-Review Stratified Subset)

| Aspect | Mentions | Positive % | Negative % |
| --- | ---: | ---: | ---: |
| Product Quality & Taste | 32,157 | 77.61% | 12.99% |
| Packaging & Condition | 21,740 | 69.94% | 19.14% |
| Usability & Performance | 17,533 | 72.17% | 19.12% |
| Price & Value | 15,729 | 72.31% | 18.25% |
| Delivery & Shipping | 7,349 | 80.17% | 15.21% |
| Customer Service | 3,901 | 68.80% | **24.74%** |

*ABSA Benchmark (8 multi-aspect mixed-clause test cases):* Aspect Precision **0.8824**, Recall **1.0000**, F1 **0.9375**, Aspect-Sentiment Accuracy **0.9333**.

### Key Statistical Findings
- **Review Length vs Sentiment:** Negative reviews are significantly longer than positive reviews (median **63.0** vs **54.0** words; Mann-Whitney U, $p < 10^{-16}$).
- **Length–Rating Correlation:** Spearman $\rho = -0.1192$ ($p < 10^{-16}$; observational correlation, not causal).
- **Aspect–Sentiment Association:** Chi-Square $\chi^2 = 1025.69$, $\text{dof} = 10$, $p = 5.46 \times 10^{-214}$ — dissatisfaction rates differ significantly across product/service aspects, peaking in **Customer Service** (24.74% negative) and **Packaging & Condition** (19.14% negative).

---

## Project Structure

```text
InsightNLP/
├── data/
│   ├── raw/                     # Raw Reviews.csv (gitignored)
│   └── processed/               # cleaned_reviews.csv, dashboard_sample.csv, aspect_mentions_sample.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_text_preprocessing.ipynb
│   ├── 03_sentiment_classification.ipynb
│   ├── 04_topic_modeling.ipynb
│   └── 05_aspect_analysis.ipynb
├── src/
│   ├── data_loader.py           # Ingestion, schema mapping, SNAP converter, deduplication
│   ├── preprocessing.py         # Cleaning, negation-preserving stopwords, lemmatization
│   ├── sentiment_model.py       # TF-IDF + NB / LogReg / LinearSVC benchmark & inference
│   ├── distilbert_benchmark.py  # Optional Hugging Face DistilBERT evaluation
│   ├── topic_modeling.py        # NMF & LDA topic modeling + UMass/NPMI coherence
│   ├── aspect_analysis.py       # Clause-level ABSA & precision/recall/F1 evaluation
│   ├── statistical_analysis.py  # Wilson CIs, trend spike detection, hypothesis tests
│   ├── insights_generator.py    # Grounded recommendations, NL Q&A, Markdown reports
│   └── pipeline.py              # End-to-end training & artifact generation CLI
├── dashboard/
│   └── app.py                   # Multi-tab Streamlit analytics & live prediction app
├── models/                      # Saved best pipeline + JSON evaluation artifacts
├── reports/                     # Generated PNG figures, CSV tables, executive report
├── tests/
│   └── test_insightnlp.py       # Unit & integration tests (pytest)
├── requirements.txt
└── README.md
```

---

## Setup & Usage

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit & integration tests
pytest -v

# 4. Run full end-to-end NLP pipeline (requires data/raw/Reviews.csv)
python -m src.pipeline --raw-csv data/raw/Reviews.csv --analytics-sample 50000 --topics 8

# 5. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```

---

## Methodological Limitations
- **Proxy Sentiment Labels:** Sentiment classes are derived from 1–5 star ratings (`1–2` Negative, `3` Neutral, `4–5` Positive) rather than human-annotated sentiment; 3-star reviews often mix praise and criticism, limiting 3-class Macro F1.
- **Historical Timeframe:** The Stanford SNAP / Kaggle Amazon Fine Food Reviews dataset covers October 1999 – October 2012. The dashboard supports uploading newer review CSVs to apply the same pipeline to current feedback.
- **Lexicon-Based ABSA:** Clause-level aspect extraction provides fast, interpretable diagnostics without GPU dependencies, though implicit sarcasm or unseen domain slang can reduce aspect recall compared to fine-tuned transformer ABSA models.
