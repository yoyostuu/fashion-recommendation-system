"""Cosine-similarity recommendation engine for fashion products."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class RecommendationMetrics:
    """Simple performance indicators for an unsupervised recommender."""

    catalog_size: int
    average_top5_similarity: float
    response_time_ms: float


class FashionRecommender:
    """Recommend products that are similar in style, category, and price behavior."""

    def __init__(self) -> None:
        self.catalog: pd.DataFrame | None = None
        self.similarity_matrix = None
        self.preprocessor = None

    def fit(self, catalog: pd.DataFrame) -> "FashionRecommender":
        """Build product vectors and calculate cosine similarity."""
        self.catalog = catalog.reset_index(drop=True).copy()

        categorical_features = [
            "brand",
            "category",
            "sub_category",
            "gender",
            "color",
            "fabric",
            "season",
            "usage",
        ]
        numeric_features = [
            "price",
            "discount_percent",
            "rating",
            "reviews",
            "discounted_price",
            "popularity_score",
        ]

        # TF-IDF handles descriptive text, one-hot handles labels, and scaling
        # keeps numeric values from overpowering the similarity calculation.
        self.preprocessor = ColumnTransformer(
            transformers=[
                (
                    "text",
                    TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
                    "combined_text",
                ),
                ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features),
                ("number", StandardScaler(), numeric_features),
            ],
            transformer_weights={
                "text": 3.0,
                "category": 8.0,
                "number": 0.2,
            },
            remainder="drop",
        )

        product_vectors = self.preprocessor.fit_transform(self.catalog)
        self.similarity_matrix = cosine_similarity(product_vectors)
        return self

    def recommend(self, product_name: str, top_n: int = 5) -> pd.DataFrame:
        """Return the top N most similar products for a selected product."""
        if self.catalog is None or self.similarity_matrix is None:
            raise ValueError("Fit the recommender before calling recommend().")

        product_index = self._find_product_index(product_name)
        scores = list(enumerate(self.similarity_matrix[product_index]))

        # Sort by similarity score, then remove the selected product itself.
        ranked_scores = sorted(scores, key=lambda item: item[1], reverse=True)
        ranked_scores = [item for item in ranked_scores if item[0] != product_index]
        top_scores = ranked_scores[:top_n]

        result = self.catalog.iloc[[index for index, _ in top_scores]].copy()
        result["similarity_score"] = [round(score, 3) for _, score in top_scores]
        return result

    def evaluate(self, sample_product: str, top_n: int = 5) -> RecommendationMetrics:
        """Calculate lightweight recommender performance metrics."""
        if self.catalog is None:
            raise ValueError("Fit the recommender before calling evaluate().")

        start = perf_counter()
        recommendations = self.recommend(sample_product, top_n=top_n)
        response_time_ms = (perf_counter() - start) * 1000

        return RecommendationMetrics(
            catalog_size=len(self.catalog),
            average_top5_similarity=float(
                round(recommendations["similarity_score"].mean(), 3)
            ),
            response_time_ms=float(round(response_time_ms, 2)),
        )

    def _find_product_index(self, product_name: str) -> int:
        """Find a product by exact product name from the Streamlit dropdown."""
        matches = self.catalog.index[self.catalog["product_name"] == product_name].tolist()
        if not matches:
            raise ValueError(f"Product not found: {product_name}")
        return matches[0]
