"""Sentiment classification training, evaluation, comparison, and inference."""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]


@dataclass
class ModelEvalResult:
    """Structured evaluation record for one sentiment classifier."""

    model_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    train_seconds: float
    infer_seconds: float
    confusion_matrix: List[List[int]]
    per_class_report: Dict[str, Any]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "Model": self.model_name,
            "Accuracy": round(self.accuracy, 4),
            "Macro_Precision": round(self.macro_precision, 4),
            "Macro_Recall": round(self.macro_recall, 4),
            "Macro_F1": round(self.macro_f1, 4),
            "Weighted_F1": round(self.weighted_f1, 4),
            "Train_Time_s": round(self.train_seconds, 2),
            "Infer_Time_s": round(self.infer_seconds, 3),
        }


def build_candidate_classifiers() -> Dict[str, Any]:
    """Build baseline and regularized classifiers to run on shared TF-IDF features."""
    lr_params = inspect.signature(LogisticRegression.__init__).parameters
    lr_reg = {"alpha": 0.5} if "alpha" in lr_params else {"C": 2.0}

    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            **lr_reg,
            solver="saga",
            max_iter=200,
            tol=1e-3,
            class_weight="balanced",
            random_state=42,
        ),
        "Linear SVM": LinearSVC(
            C=0.8,
            class_weight="balanced",
            random_state=42,
        ),
    }


def build_candidate_pipelines(
    max_features: int = 35000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> Dict[str, Pipeline]:
    """Build baseline and regularized TF-IDF sentiment classification pipelines."""
    tfidf_kwargs = dict(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
    )
    return {
        name: Pipeline([("tfidf", TfidfVectorizer(**tfidf_kwargs)), ("clf", clf)])
        for name, clf in build_candidate_classifiers().items()
    }


def make_leakage_safe_split(
    df: pd.DataFrame,
    text_col: str = "Cleaned_Review",
    label_col: str = "Sentiment",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Deduplicate text before stratified splitting to prevent train/test leakage."""
    work = df[[text_col, label_col]].dropna().copy()
    work[text_col] = work[text_col].astype(str).str.strip()
    work = work[work[text_col] != ""]
    work = work.drop_duplicates(subset=[text_col], keep="first")

    return train_test_split(
        work[text_col],
        work[label_col],
        test_size=test_size,
        stratify=work[label_col],
        random_state=random_state,
    )


def evaluate_predictions(
    model_name: str,
    y_true: pd.Series | np.ndarray | List[str],
    y_pred: pd.Series | np.ndarray | List[str],
    train_seconds: float,
    infer_seconds: float,
    labels: List[str] = SENTIMENT_LABELS,
) -> ModelEvalResult:
    """Compute multi-class evaluation metrics and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return ModelEvalResult(
        model_name=model_name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_precision=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        train_seconds=train_seconds,
        infer_seconds=infer_seconds,
        confusion_matrix=cm.tolist(),
        per_class_report=report,
    )


def train_and_compare_models(
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    max_features: int = 35000,
) -> Tuple[Dict[str, Pipeline], List[ModelEvalResult], str]:
    """Train all classical ML baselines on shared TF-IDF features and pick best Macro F1."""
    t_vec0 = time.perf_counter()
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        max_df=0.95,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    vec_seconds = time.perf_counter() - t_vec0

    candidates = build_candidate_classifiers()
    fitted_models: Dict[str, Pipeline] = {}
    eval_results: List[ModelEvalResult] = []

    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(X_train_vec, y_train)
        train_s = (time.perf_counter() - t0) + vec_seconds

        t1 = time.perf_counter()
        preds = clf.predict(X_test_vec)
        infer_s = time.perf_counter() - t1

        res = evaluate_predictions(name, y_test, preds, train_s, infer_s)
        fitted_models[name] = Pipeline([("tfidf", vectorizer), ("clf", clf)])
        eval_results.append(res)

    best_result = max(eval_results, key=lambda r: r.macro_f1)
    return fitted_models, eval_results, best_result.model_name


def predict_sentiment_with_confidence(
    model: Pipeline,
    texts: List[str],
) -> List[Dict[str, Any]]:
    """Predict sentiment labels and confidence scores for raw or cleaned texts."""
    preds = model.predict(texts)
    clf = model.named_steps.get("clf")
    classes = list(model.classes_)

    probs: Optional[np.ndarray] = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(texts)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(texts)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)

    outputs: List[Dict[str, Any]] = []
    for idx, label in enumerate(preds):
        conf = float(np.max(probs[idx])) if probs is not None else 1.0
        dist = (
            {str(c): round(float(probs[idx][j]), 4) for j, c in enumerate(classes)}
            if probs is not None
            else {str(label): 1.0}
        )
        outputs.append(
            {
                "sentiment": str(label),
                "confidence": round(conf, 4),
                "probabilities": dist,
                "model_type": type(clf).__name__ if clf is not None else "Pipeline",
            }
        )
    return outputs


def extract_top_sentiment_features(
    model: Pipeline,
    top_n: int = 15,
) -> Dict[str, List[Tuple[str, float]]]:
    """Inspect top predictive n-grams per class from Logistic Regression or LinearSVC."""
    vectorizer = model.named_steps.get("tfidf")
    clf = model.named_steps.get("clf")
    if vectorizer is None or clf is None or not hasattr(clf, "coef_"):
        return {}

    feature_names = vectorizer.get_feature_names_out()
    coef = clf.coef_
    classes = list(clf.classes_)

    top_features: Dict[str, List[Tuple[str, float]]] = {}
    for idx, cls in enumerate(classes):
        weights = coef[idx]
        top_idx = np.argsort(weights)[-top_n:][::-1]
        top_features[str(cls)] = [
            (str(feature_names[i]), round(float(weights[i]), 4)) for i in top_idx
        ]
    return top_features


def save_model_artifacts(
    best_model: Pipeline,
    best_name: str,
    eval_results: List[ModelEvalResult],
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
) -> None:
    """Persist the winning model pipeline and structured evaluation tables."""
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, models_dir / "best_sentiment_model.joblib")

    summary_rows = [r.to_summary_dict() for r in eval_results]
    pd.DataFrame(summary_rows).to_csv(reports_dir / "model_comparison.csv", index=False)

    payload = {
        "best_model": best_name,
        "labels": SENTIMENT_LABELS,
        "results": [
            {
                **r.to_summary_dict(),
                "confusion_matrix": r.confusion_matrix,
                "per_class_report": r.per_class_report,
            }
            for r in eval_results
        ],
    }
    (models_dir / "model_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
