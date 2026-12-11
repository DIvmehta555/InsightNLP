"""Data ingestion, validation, quality profiling, and schema normalization for InsightNLP."""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_AMAZON_COLUMNS = ["Score", "Text"]
DEFAULT_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "id": ("Id", "id", "review_id", "ReviewId"),
    "product_id": ("ProductId", "product_id", "asin", "item_id", "Product"),
    "user_id": ("UserId", "user_id", "reviewerID", "customer_id"),
    "score": ("Score", "score", "rating", "Rating", "stars", "Stars"),
    "time": ("Time", "time", "unixReviewTime", "timestamp", "Review_Date", "date", "Date"),
    "summary": ("Summary", "summary", "title", "Title", "review_title"),
    "text": ("Text", "text", "review_text", "reviewText", "review", "Review", "comment", "feedback"),
    "helpful_num": ("HelpfulnessNumerator", "helpful_numerator", "helpful_votes"),
    "helpful_den": ("HelpfulnessDenominator", "helpful_denominator", "total_votes"),
}


def assign_sentiment(score: float | int | None) -> str:
    """Map a 1-5 star rating to a 3-class proxy sentiment label.

    Note: Rating-based labels are a proxy rather than human-annotated sentiment;
    3-star reviews often contain mixed praise and complaints.
    """
    if pd.isna(score):
        return "Neutral"
    val = float(score)
    if val <= 2.0:
        return "Negative"
    if val < 4.0:
        return "Neutral"
    return "Positive"


def resolve_columns(
    df: pd.DataFrame,
    custom_mapping: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, Optional[str]]:
    """Resolve standard internal roles to actual columns in an arbitrary review CSV."""
    cols = set(df.columns)
    resolved: Dict[str, Optional[str]] = {}
    for role, aliases in DEFAULT_COLUMN_ALIASES.items():
        if custom_mapping and custom_mapping.get(role) in cols:
            resolved[role] = custom_mapping[role]
            continue
        match = next((a for a in aliases if a in cols), None)
        resolved[role] = match
    return resolved


def inspect_data_quality(df: pd.DataFrame) -> Dict[str, object]:
    """Compute missing value summary and duplicate statistics without mutating df."""
    missing = df.isnull().sum()
    missing_pct = (missing / max(len(df), 1) * 100).round(3)
    missing_df = pd.DataFrame(
        {
            "Column": missing.index,
            "Missing_Count": missing.values,
            "Missing_Pct": missing_pct.values,
        }
    )

    dup_rows = int(df.duplicated().sum())
    dup_id = int(df["Id"].duplicated().sum()) if "Id" in df.columns else 0
    dup_text = (
        int(df["Text"].dropna().duplicated().sum()) if "Text" in df.columns else 0
    )
    dup_user_text = (
        int(df.duplicated(subset=["UserId", "Time", "Text"]).sum())
        if {"UserId", "Time", "Text"}.issubset(df.columns)
        else 0
    )

    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_table": missing_df,
        "duplicate_rows": dup_rows,
        "duplicate_ids": dup_id,
        "duplicate_texts": dup_text,
        "duplicate_user_time_text": dup_user_text,
    }


def load_reviews_csv(
    source: str | Path | object,
    nrows: Optional[int] = None,
    custom_mapping: Optional[Dict[str, Optional[str]]] = None,
) -> pd.DataFrame:
    """Load an Amazon review CSV (or compatible uploaded CSV) and normalize standard fields."""
    df = pd.read_csv(source, nrows=nrows, low_memory=False)
    col_map = resolve_columns(df, custom_mapping=custom_mapping)

    if not col_map["text"]:
        raise ValueError(
            "Input CSV must contain a review text column (e.g., 'Text', 'review_text', or 'feedback')."
        )

    out = df.copy()

    # Standardize core columns if loaded from a non-Amazon CSV
    if col_map["text"] != "Text":
        out["Text"] = out[col_map["text"]]
    if col_map["summary"] and col_map["summary"] != "Summary":
        out["Summary"] = out[col_map["summary"]]
    elif "Summary" not in out.columns:
        out["Summary"] = ""

    if col_map["score"] and col_map["score"] != "Score":
        out["Score"] = pd.to_numeric(out[col_map["score"]], errors="coerce")
    elif "Score" in out.columns:
        out["Score"] = pd.to_numeric(out["Score"], errors="coerce")

    if col_map["product_id"] and col_map["product_id"] != "ProductId":
        out["ProductId"] = out[col_map["product_id"]].astype(str)
    elif "ProductId" not in out.columns:
        out["ProductId"] = "UNKNOWN_PRODUCT"

    if col_map["id"] and col_map["id"] != "Id":
        out["Id"] = out[col_map["id"]]
    elif "Id" not in out.columns:
        out["Id"] = np.arange(1, len(out) + 1)

    # Parse timestamps (supports Unix seconds or ISO date strings)
    time_col = col_map["time"]
    if time_col and time_col in out.columns:
        numeric_time = pd.to_numeric(out[time_col], errors="coerce")
        if numeric_time.notna().mean() > 0.8:
            out["Review_Date"] = pd.to_datetime(numeric_time, unit="s", errors="coerce")
        else:
            out["Review_Date"] = pd.to_datetime(out[time_col], errors="coerce")
    else:
        out["Review_Date"] = pd.NaT

    out["Year"] = out["Review_Date"].dt.year
    out["Month"] = out["Review_Date"].dt.month
    out["YearMonth"] = out["Review_Date"].dt.to_period("M").astype(str)
    out.loc[out["Review_Date"].isna(), "YearMonth"] = pd.NA

    out["Summary"] = out["Summary"].fillna("").astype(str)
    out["Text"] = out["Text"].fillna("").astype(str)
    out["Full_Review"] = (out["Summary"] + " " + out["Text"]).str.strip()
    out = out[out["Full_Review"] != ""].copy()

    out["Review_Length"] = out["Text"].str.split().str.len()
    out["Char_Length"] = out["Text"].str.len()

    if "HelpfulnessNumerator" in out.columns and "HelpfulnessDenominator" in out.columns:
        den = pd.to_numeric(out["HelpfulnessDenominator"], errors="coerce").fillna(0)
        num = pd.to_numeric(out["HelpfulnessNumerator"], errors="coerce").fillna(0)
        out["Helpfulness_Ratio"] = np.where(den > 0, np.clip(num / den, 0.0, 1.0), np.nan)

    if "Score" in out.columns and out["Score"].notna().any():
        out["Sentiment"] = out["Score"].apply(assign_sentiment)

    return out


def deduplicate_reviews(
    df: pd.DataFrame,
    subset: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Remove duplicate reviews to prevent evaluation data leakage.

    In Amazon Fine Food Reviews, identical review text frequently appears across
    multiple product variants (flavors/pack sizes). Deduplicating by normalized
    Full_Review prevents the same review from appearing in both train and test splits.
    """
    out = df.copy()
    if subset is not None:
        return out.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)

    key = out["Full_Review"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    out = out.loc[~key.duplicated(keep="first")].reset_index(drop=True)
    return out


def convert_snap_finefoods_to_csv(
    gz_path: str | Path,
    csv_out_path: str | Path,
) -> Path:
    """Convert Stanford SNAP finefoods.txt.gz into Kaggle-compatible Reviews.csv."""
    gz_path = Path(gz_path)
    csv_out_path = Path(csv_out_path)
    csv_out_path.parent.mkdir(parents=True, exist_ok=True)

    field_map = {
        "product/productId": "ProductId",
        "review/userId": "UserId",
        "review/profileName": "ProfileName",
        "review/helpfulness": "Helpfulness",
        "review/score": "Score",
        "review/time": "Time",
        "review/summary": "Summary",
        "review/text": "Text",
    }

    rows = []
    current: Dict[str, str] = {}
    review_id = 0

    with gzip.open(gz_path, "rt", encoding="latin-1", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                if current:
                    review_id += 1
                    help_str = current.get("Helpfulness", "0/0")
                    parts = help_str.split("/")
                    h_num = int(parts[0]) if len(parts) == 2 and parts[0].isdigit() else 0
                    h_den = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
                    rows.append(
                        {
                            "Id": review_id,
                            "ProductId": current.get("ProductId", ""),
                            "UserId": current.get("UserId", ""),
                            "ProfileName": current.get("ProfileName", ""),
                            "HelpfulnessNumerator": h_num,
                            "HelpfulnessDenominator": h_den,
                            "Score": int(float(current.get("Score", 0))),
                            "Time": int(current.get("Time", 0)),
                            "Summary": current.get("Summary", ""),
                            "Text": current.get("Text", ""),
                        }
                    )
                    current = {}
                continue

            m = re.match(r"^([^:]+):\s*(.*)$", line)
            if m:
                raw_key, val = m.group(1), m.group(2)
                mapped = field_map.get(raw_key)
                if mapped:
                    current[mapped] = val

    if current:
        review_id += 1
        help_str = current.get("Helpfulness", "0/0")
        parts = help_str.split("/")
        h_num = int(parts[0]) if len(parts) == 2 and parts[0].isdigit() else 0
        h_den = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
        rows.append(
            {
                "Id": review_id,
                "ProductId": current.get("ProductId", ""),
                "UserId": current.get("UserId", ""),
                "ProfileName": current.get("ProfileName", ""),
                "HelpfulnessNumerator": h_num,
                "HelpfulnessDenominator": h_den,
                "Score": int(float(current.get("Score", 0))),
                "Time": int(current.get("Time", 0)),
                "Summary": current.get("Summary", ""),
                "Text": current.get("Text", ""),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(csv_out_path, index=False)
    return csv_out_path
