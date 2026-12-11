"""Optional DistilBERT sentiment benchmark for comparing transformer inference vs TF-IDF baselines."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.sentiment_model import SENTIMENT_LABELS, evaluate_predictions


def _map_hf_label_to_3class(label: str, score: float, neutral_band: float = 0.65) -> str:
    """Map SST-2 binary DistilBERT output into 3-class sentiment with a low-confidence neutral band."""
    if score < neutral_band:
        return "Neutral"
    upper = label.upper()
    if "POS" in upper:
        return "Positive"
    if "NEG" in upper:
        return "Negative"
    return "Neutral"


def benchmark_distilbert_on_sample(
    X_test: pd.Series,
    y_test: pd.Series,
    sample_size: int = 1000,
    model_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
    random_state: int = 42,
    save_json_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Benchmark pretrained DistilBERT on a stratified subset of the leakage-safe test split.

    Requires optional dependencies: `transformers` and `torch`.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ImportError(
            "Install optional dependencies (`pip install transformers torch`) to run DistilBERT."
        ) from exc

    eval_df = pd.DataFrame({"text": X_test.values, "label": y_test.values})
    if len(eval_df) > sample_size:
        from sklearn.model_selection import train_test_split

        eval_df, _ = train_test_split(
            eval_df,
            train_size=sample_size,
            stratify=eval_df["label"],
            random_state=random_state,
        )
        eval_df = eval_df.reset_index(drop=True)

    clf = pipeline(
        "sentiment-analysis",
        model=model_name,
        truncation=True,
        max_length=256,
        device=-1,
    )

    texts: List[str] = eval_df["text"].astype(str).tolist()
    t0 = time.perf_counter()
    raw_outputs = clf(texts, batch_size=32)
    infer_s = time.perf_counter() - t0

    preds = [
        _map_hf_label_to_3class(item["label"], float(item["score"]))
        for item in raw_outputs
    ]
    res = evaluate_predictions(
        model_name=f"DistilBERT ({model_name}, n={len(eval_df)})",
        y_true=eval_df["label"].tolist(),
        y_pred=preds,
        train_seconds=0.0,
        infer_seconds=infer_s,
        labels=SENTIMENT_LABELS,
    )

    payload = {
        **res.to_summary_dict(),
        "confusion_matrix": res.confusion_matrix,
        "per_class_report": res.per_class_report,
        "note": "Zero-shot binary SST-2 checkpoint mapped to 3 classes via confidence neutral band; evaluated on a stratified subset.",
    }
    if save_json_path is not None:
        Path(save_json_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
