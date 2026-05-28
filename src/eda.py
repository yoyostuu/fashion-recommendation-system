"""Exploratory data analysis charts for the Streamlit app."""

from __future__ import annotations

import pandas as pd
import plotly.express as px


def category_distribution_chart(df: pd.DataFrame):
    """Show how many products are available in each top-level category."""
    category_counts = df["category"].value_counts().reset_index()
    category_counts.columns = ["category", "product_count"]
    return px.bar(
        category_counts,
        x="category",
        y="product_count",
        color="category",
        title="Product Count by Category",
    )


def price_distribution_chart(df: pd.DataFrame):
    """Show how prices are distributed across the product catalog."""
    return px.histogram(
        df,
        x="price",
        nbins=12,
        color="category",
        title="Price Distribution by Category",
    )


def rating_vs_price_chart(df: pd.DataFrame):
    """Compare rating, price, discount, and review volume in one view."""
    return px.scatter(
        df,
        x="price",
        y="rating",
        size="reviews",
        color="category",
        hover_name="product_name",
        title="Rating vs Price with Review Volume",
    )


def usage_chart(df: pd.DataFrame):
    """Show common e-commerce use cases such as casual, formal, and sports."""
    usage_counts = df["usage"].value_counts().reset_index()
    usage_counts.columns = ["usage", "product_count"]
    return px.pie(
        usage_counts,
        names="usage",
        values="product_count",
        title="Catalog Split by Usage Occasion",
        hole=0.35,
    )
