"""Streamlit UI for the Fashion Product Recommendation System."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_preprocessing import prepare_catalog
from src.eda import (
    category_distribution_chart,
    price_distribution_chart,
    rating_vs_price_chart,
    usage_chart,
)
from src.recommender import FashionRecommender


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "fashion_products.csv"


@st.cache_data
def load_catalog() -> pd.DataFrame:
    """Load and preprocess the catalog once for a fast app experience."""
    return prepare_catalog(DATA_PATH)


@st.cache_resource
def build_recommender(catalog: pd.DataFrame) -> FashionRecommender:
    """Train the cosine similarity recommender once and reuse it."""
    return FashionRecommender().fit(catalog)


def format_currency(value: float) -> str:
    """Format product prices in a simple e-commerce style."""
    return f"INR {value:,.0f}"


def main() -> None:
    st.set_page_config(
        page_title="Fashion Product Recommendation System",
        layout="wide",
    )

    catalog = load_catalog()
    recommender = build_recommender(catalog)

    st.title("Fashion Product Recommendation System")
    st.caption(
        "A beginner-friendly content-based recommender using Pandas, NumPy, "
        "Scikit-learn, TF-IDF, one-hot encoding, scaling, and cosine similarity."
    )

    with st.sidebar:
        st.header("Recommendation Controls")
        selected_category = st.selectbox(
            "Filter category",
            ["All"] + sorted(catalog["category"].unique().tolist()),
        )

        filtered_catalog = catalog
        if selected_category != "All":
            filtered_catalog = catalog[catalog["category"] == selected_category]

        selected_product = st.selectbox(
            "Select a product",
            filtered_catalog["product_name"].sort_values().tolist(),
        )
        top_n = st.slider("Number of recommendations", min_value=5, max_value=10, value=5)

    selected_row = catalog[catalog["product_name"] == selected_product].iloc[0]

    st.subheader("Selected Product")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Category", selected_row["category"])
    col2.metric("Price", format_currency(selected_row["price"]))
    col3.metric("Rating", f"{selected_row['rating']:.1f}/5")
    col4.metric("Reviews", f"{selected_row['reviews']:,}")

    st.write(
        f"**{selected_row['product_name']}** by **{selected_row['brand']}** | "
        f"{selected_row['gender']} | {selected_row['color']} | "
        f"{selected_row['usage']} | {selected_row['season']}"
    )
    st.write(selected_row["description"])

    st.subheader("Recommended Similar Products")
    recommendations = recommender.recommend(selected_product, top_n=top_n)

    display_columns = [
        "product_name",
        "brand",
        "category",
        "sub_category",
        "gender",
        "color",
        "price",
        "discount_percent",
        "rating",
        "reviews",
        "similarity_score",
    ]
    st.dataframe(
        recommendations[display_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Why These Products Were Recommended")
    st.write(
        "The model compares product text, category labels, style attributes, "
        "pricing, ratings, discounts, and review activity. Products with higher "
        "cosine similarity are closer to the selected item in the feature space."
    )

    metrics = recommender.evaluate(selected_product, top_n=5)
    perf1, perf2, perf3 = st.columns(3)
    perf1.metric("Catalog Size", metrics.catalog_size)
    perf2.metric("Avg Top-5 Similarity", metrics.average_top5_similarity)
    perf3.metric("Response Time", f"{metrics.response_time_ms} ms")

    st.subheader("Exploratory Data Analysis")
    chart1, chart2 = st.columns(2)
    chart1.plotly_chart(category_distribution_chart(catalog), use_container_width=True)
    chart2.plotly_chart(usage_chart(catalog), use_container_width=True)

    chart3, chart4 = st.columns(2)
    chart3.plotly_chart(price_distribution_chart(catalog), use_container_width=True)
    chart4.plotly_chart(rating_vs_price_chart(catalog), use_container_width=True)


if __name__ == "__main__":
    main()
