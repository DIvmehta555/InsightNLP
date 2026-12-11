"""Topic modeling (NMF & LDA), TF-IDF keyword extraction, and coherence evaluation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.preprocessing import TOPIC_EXTRA_STOPWORDS


TOPIC_NAME_HINTS: Dict[str, Tuple[str, ...]] = {
    "Delivery & Shipping": ("shipping", "delivery", "arrived", "late", "fast", "box", "shipped", "day", "week"),
    "Packaging & Damage": ("package", "packaging", "bag", "broken", "damaged", "seal", "opened", "crushed", "can"),
    "Coffee & Beverages": ("coffee", "cup", "roast", "tea", "kcup", "keurig", "brew", "blend", "bean", "drink"),
    "Pet Food & Treats": ("dog", "cat", "treat", "treats", "pet", "puppy", "kitty", "chew", "food"),
    "Snacks & Taste": ("taste", "flavor", "sweet", "chocolate", "snack", "bar", "chip", "chips", "crunch", "salt"),
    "Pricing & Value": ("price", "expensive", "worth", "money", "cheap", "cost", "value", "store", "grocery"),
    "Customer Service & Refunds": ("refund", "return", "seller", "customer", "service", "company", "response"),
    "Freshness & Expiration": ("fresh", "stale", "expired", "expiration", "date", "old", "smell", "mold"),
}


def extract_tfidf_keywords(
    texts: pd.Series | List[str],
    top_n: int = 20,
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 10000,
) -> pd.DataFrame:
    """Extract highest-scoring TF-IDF keywords and bigrams across a corpus."""
    clean_texts = [str(t) for t in texts if str(t).strip()]
    if not clean_texts:
        return pd.DataFrame(columns=["Keyword", "Mean_TFIDF", "Doc_Freq"])

    extra_stop = list(TOPIC_EXTRA_STOPWORDS)
    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words=extra_stop,
        min_df=min(3, max(1, len(clean_texts) // 100)),
        max_df=0.85,
    )
    mat = vec.fit_transform(clean_texts)
    mean_scores = np.asarray(mat.mean(axis=0)).ravel()
    doc_freq = np.asarray((mat > 0).sum(axis=0)).ravel()
    vocab = vec.get_feature_names_out()

    top_idx = np.argsort(mean_scores)[-top_n:][::-1]
    return pd.DataFrame(
        {
            "Keyword": vocab[top_idx],
            "Mean_TFIDF": np.round(mean_scores[top_idx], 5),
            "Doc_Freq": doc_freq[top_idx].astype(int),
        }
    )


def _infer_topic_label(keywords: List[str], topic_id: int) -> str:
    """Map top topic keywords to a clean business theme name."""
    kw_set = set(keywords[:10])
    best_label = None
    best_overlap = 0
    for label, hints in TOPIC_NAME_HINTS.items():
        overlap = len(kw_set.intersection(hints))
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label

    if best_label and best_overlap >= 2:
        return best_label
    return f"Topic {topic_id + 1}: " + ", ".join(keywords[:3]).title()


def compute_umass_npmi_coherence(
    dtm: Any,
    feature_names: np.ndarray,
    topic_keywords_indices: List[List[int]],
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """Compute average UMass and NPMI topic coherence from a binary document-term matrix."""
    bin_dtm = (dtm > 0).astype(np.int32)
    n_docs = bin_dtm.shape[0]
    if n_docs == 0:
        return 0.0, 0.0

    doc_freqs = np.asarray(bin_dtm.sum(axis=0)).ravel()
    umass_scores: List[float] = []
    npmi_scores: List[float] = []

    for word_indices in topic_keywords_indices:
        if len(word_indices) < 2:
            continue
        sub = bin_dtm[:, word_indices].toarray()
        co_mat = sub.T @ sub
        k = len(word_indices)
        topic_umass = []
        topic_npmi = []

        for i in range(1, k):
            for j in range(i):
                wi, wj = word_indices[i], word_indices[j]
                d_wi = doc_freqs[wi]
                d_wj = doc_freqs[wj]
                d_pair = co_mat[i, j]

                # UMass coherence: log((D(wi, wj) + 1) / D(wj))
                topic_umass.append(math.log((d_pair + 1.0) / max(d_wj, 1)))

                # NPMI coherence
                p_i = d_wi / n_docs
                p_j = d_wj / n_docs
                p_ij = d_pair / n_docs
                if p_ij > 0 and p_i > 0 and p_j > 0:
                    pmi = math.log(p_ij / (p_i * p_j) + eps)
                    topic_npmi.append(pmi / (-math.log(p_ij + eps)))
                else:
                    topic_npmi.append(-1.0)

        if topic_umass:
            umass_scores.append(float(np.mean(topic_umass)))
            npmi_scores.append(float(np.mean(topic_npmi)))

    return (
        round(float(np.mean(umass_scores)), 4) if umass_scores else 0.0,
        round(float(np.mean(npmi_scores)), 4) if npmi_scores else 0.0,
    )


class TopicModeler:
    """NMF and LDA topic modeling pipeline with automatic labeling and coherence metrics."""

    def __init__(
        self,
        method: str = "nmf",
        n_topics: int = 8,
        max_features: int = 6000,
        ngram_range: Tuple[int, int] = (1, 2),
        random_state: int = 42,
    ) -> None:
        method_norm = method.lower().strip()
        if method_norm not in {"nmf", "lda"}:
            raise ValueError("method must be 'nmf' or 'lda'")
        self.method = method_norm
        self.n_topics = n_topics
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.random_state = random_state

        self.vectorizer: Optional[TfidfVectorizer | CountVectorizer] = None
        self.model: Optional[NMF | LatentDirichletAllocation] = None
        self.topic_info_: List[Dict[str, Any]] = []
        self.coherence_umass_: float = 0.0
        self.coherence_npmi_: float = 0.0

    def fit(self, texts: pd.Series | List[str], top_n_words: int = 10) -> "TopicModeler":
        """Fit NMF or LDA topic model and compute topic labels + coherence."""
        docs = [str(t) for t in texts if str(t).strip()]
        if len(docs) < max(self.n_topics, 5):
            raise ValueError("Not enough non-empty documents to fit topic model.")

        stop_list = list(TOPIC_EXTRA_STOPWORDS)
        min_df = min(5, max(1, len(docs) // 200))

        if self.method == "nmf":
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words=stop_list,
                min_df=min_df,
                max_df=0.85,
            )
            dtm = self.vectorizer.fit_transform(docs)
            self.model = NMF(
                n_components=self.n_topics,
                random_state=self.random_state,
                init="nndsvda",
                max_iter=300,
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words=stop_list,
                min_df=min_df,
                max_df=0.85,
            )
            dtm = self.vectorizer.fit_transform(docs)
            self.model = LatentDirichletAllocation(
                n_components=self.n_topics,
                random_state=self.random_state,
                learning_method="online",
                max_iter=15,
            )

        doc_topic = self.model.fit_transform(dtm)
        feature_names = self.vectorizer.get_feature_names_out()
        components = self.model.components_

        top_indices_per_topic: List[List[int]] = []
        raw_topics: List[Dict[str, Any]] = []
        dominant_topics = np.argmax(doc_topic, axis=1)
        topic_counts = np.bincount(dominant_topics, minlength=self.n_topics)

        used_labels: Dict[str, int] = {}
        for tid in range(self.n_topics):
            weights = components[tid]
            top_idx = np.argsort(weights)[-top_n_words:][::-1].tolist()
            top_indices_per_topic.append(top_idx)
            kws = [str(feature_names[i]) for i in top_idx]
            base_label = _infer_topic_label(kws, tid)
            if base_label in used_labels:
                used_labels[base_label] += 1
                label = f"{base_label} ({used_labels[base_label]})"
            else:
                used_labels[base_label] = 1
                label = base_label

            raw_topics.append(
                {
                    "topic_id": tid,
                    "label": label,
                    "keywords": kws,
                    "top_keywords_str": ", ".join(kws[:8]),
                    "doc_count": int(topic_counts[tid]),
                    "doc_share_pct": round(float(topic_counts[tid] / len(docs) * 100), 2),
                }
            )

        self.topic_info_ = raw_topics
        self.coherence_umass_, self.coherence_npmi_ = compute_umass_npmi_coherence(
            dtm, feature_names, top_indices_per_topic
        )
        return self

    def transform(self, texts: pd.Series | List[str]) -> pd.DataFrame:
        """Assign dominant topic ID, label, and confidence score to each document."""
        if self.vectorizer is None or self.model is None:
            raise RuntimeError("TopicModeler must be fitted before transform().")

        docs = [str(t) if t is not None else "" for t in texts]
        dtm = self.vectorizer.transform(docs)
        doc_topic = self.model.transform(dtm)
        row_sums = doc_topic.sum(axis=1, keepdims=True)
        probs = np.divide(
            doc_topic,
            np.where(row_sums > 0, row_sums, 1.0),
        )
        dom_id = np.argmax(probs, axis=1)
        dom_conf = np.max(probs, axis=1)
        label_map = {t["topic_id"]: t["label"] for t in self.topic_info_}

        return pd.DataFrame(
            {
                "Topic_ID": dom_id.astype(int),
                "Topic_Label": [label_map[int(i)] for i in dom_id],
                "Topic_Confidence": np.round(dom_conf, 4),
            }
        )

    def get_topics_dataframe(self) -> pd.DataFrame:
        """Return structured summary table of discovered topics."""
        return pd.DataFrame(self.topic_info_)


def topic_sentiment_breakdown(
    df: pd.DataFrame,
    topic_col: str = "Topic_Label",
    sentiment_col: str = "Sentiment",
) -> pd.DataFrame:
    """Compute review counts and negative sentiment rate per discovered topic."""
    if topic_col not in df.columns or sentiment_col not in df.columns:
        return pd.DataFrame()

    ct = pd.crosstab(df[topic_col], df[sentiment_col])
    for col in ("Negative", "Neutral", "Positive"):
        if col not in ct.columns:
            ct[col] = 0
    ct["Total"] = ct[["Negative", "Neutral", "Positive"]].sum(axis=1)
    ct["Negative_Pct"] = (ct["Negative"] / ct["Total"].replace(0, np.nan) * 100).round(2)
    ct["Positive_Pct"] = (ct["Positive"] / ct["Total"].replace(0, np.nan) * 100).round(2)
    return ct.sort_values("Total", ascending=False).reset_index()
