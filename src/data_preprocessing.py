"""Data loading, cleaning, preprocessing, and feature engineering utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TEXT_COLUMNS = [
    "product_name",
    "brand",
    "category",
    "sub_category",
    "gender",
    "color",
    "fabric",
    "season",
    "usage",
    "description",
]

NUMERIC_COLUMNS = ["price", "discount_percent", "rating", "reviews"]


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the fashion catalog from a CSV file."""
    return pd.read_csv(csv_path)


def clean_fashion_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean common e-commerce catalog issues before modeling."""
    cleaned = df.copy()

    # Standardize column names so the rest of the code can rely on one format.
    cleaned.columns = (
        cleaned.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    )

    # Remove exact duplicate rows and duplicate product ids.
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.drop_duplicates(subset=["product_id"], keep="first")

    # Clean text fields by trimming spaces and replacing missing values.
    for column in TEXT_COLUMNS:
        cleaned[column] = (
            cleaned[column]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace("", "unknown")
        )

    # Convert numeric fields safely. Invalid values become missing and are filled.
    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    # Keep product values inside realistic business ranges.
    cleaned["price"] = cleaned["price"].clip(lower=100)
    cleaned["discount_percent"] = cleaned["discount_percent"].clip(lower=0, upper=90)
    cleaned["rating"] = cleaned["rating"].clip(lower=1, upper=5)
    cleaned["reviews"] = cleaned["reviews"].clip(lower=0).astype(int)

    return cleaned.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from the cleaned catalog."""
    featured = df.copy()

    # Discounted price is a business-friendly feature users understand.
    featured["discounted_price"] = (
        featured["price"] * (1 - featured["discount_percent"] / 100)
    ).round(2)

    # Review counts are usually skewed, so log1p makes popularity less extreme.
    featured["review_log"] = np.log1p(featured["reviews"])

    # A simple popularity score combines product quality and customer activity.
    featured["popularity_score"] = (
        featured["rating"] * 0.7 + featured["review_log"] * 0.3
    ).round(3)

    # Text profile gives TF-IDF rich product context for similarity matching.
    featured["combined_text"] = (
        featured["product_name"]
        + " "
        + featured["brand"]
        + " "
        + featured["category"]
        + " "
        + featured["sub_category"]
        + " "
        + featured["gender"]
        + " "
        + featured["color"]
        + " "
        + featured["fabric"]
        + " "
        + featured["season"]
        + " "
        + featured["usage"]
        + " "
        + featured["description"]
    ).str.lower()

    return featured


def prepare_catalog(csv_path: str | Path) -> pd.DataFrame:
    """Load, clean, and enrich the catalog in one beginner-friendly function."""
    raw = load_raw_data(csv_path)
    cleaned = clean_fashion_data(raw)
    return engineer_features(cleaned)
