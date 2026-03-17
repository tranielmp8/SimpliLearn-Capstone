"""
InsightForge – Analytics & Visualisations
All matplotlib / pandas analysis functions used by the Streamlit UI.
Each function returns a matplotlib Figure so Streamlit can render it with
st.pyplot(fig).
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = ["#4361EE", "#3A0CA3", "#7209B7", "#F72585", "#4CC9F0"]


# ── Helper ────────────────────────────────────────────────────────────────────

def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=10)
    if ylabel: ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


# ── 1. Gender distribution ────────────────────────────────────────────────────

def plot_gender_distribution(df: pd.DataFrame) -> plt.Figure:
    counts = df["Customer_Gender"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index, autopct="%1.0f%%",
        colors=PALETTE[:len(counts)], startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5}
    )
    for t in autotexts: t.set_fontsize(10)
    ax.set_title("Customer Gender Distribution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


# ── 2. Age distribution ───────────────────────────────────────────────────────

def plot_age_distribution(df: pd.DataFrame) -> plt.Figure:
    ages = df[df["Customer_Age"] > 0]["Customer_Age"]
    bins = [0, 20, 35, 50, 65, 100]
    labels = ["<20", "20-34", "35-49", "50-64", "65+"]
    df2 = pd.cut(ages, bins=bins, labels=labels)
    counts = df2.value_counts().reindex(labels, fill_value=0)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=PALETTE, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, padding=3, fontsize=9)
    _style(ax, "Customer Age Group Distribution", "Age Group", "Count")
    fig.tight_layout()
    return fig


# ── 3. Sales by product ───────────────────────────────────────────────────────

def plot_summary_availability(df: pd.DataFrame) -> plt.Figure:
    counts = df["Product"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values,
                  color=PALETTE[:len(counts)], edgecolor="white")
    ax.bar_label(bars, padding=3, fontsize=10)
    _style(ax, "Sales Records by Product", "Product", "Count")
    fig.tight_layout()
    return fig


# ── 4. Revenue by product ─────────────────────────────────────────────────────

def plot_diagnosis_keywords(df: pd.DataFrame) -> plt.Figure:
    revenue = df.groupby("Product")["Sales"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(revenue.index, revenue.values,
                   color=PALETTE[:len(revenue)], edgecolor="white")
    ax.bar_label(bars, padding=3, fontsize=9,
                 labels=[f"${v:,}" for v in revenue.values])
    _style(ax, "Total Revenue by Product", "Revenue ($)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ── 5. Regional sales ─────────────────────────────────────────────────────────

def plot_geo_distribution(df: pd.DataFrame) -> plt.Figure:
    revenue = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(revenue.index, revenue.values,
                  color=PALETTE[:len(revenue)], edgecolor="white")
    ax.bar_label(bars, padding=3, fontsize=9,
                 labels=[f"${v:,}" for v in revenue.values])
    _style(ax, "Total Revenue by Region", "Region", "Revenue ($)")
    fig.tight_layout()
    return fig


# ── 6. Customer satisfaction by gender ───────────────────────────────────────

def plot_age_gender_segmentation(df: pd.DataFrame) -> plt.Figure:
    seg = df[df["Customer_Age"] > 0].groupby("Customer_Gender")["Customer_Age"]
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"Male": "#4361EE", "Female": "#F72585"}
    for gender, grp in seg:
        ax.scatter(
            grp.index, grp.values,
            label=gender, color=colors.get(gender, "#7209B7"),
            s=30, alpha=0.5, edgecolors="white", linewidths=0.5
        )
    ax.set_xlabel("Record Index", fontsize=10)
    ax.set_ylabel("Customer Age", fontsize=10)
    _style(ax, "Customer Age by Gender")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# ── Summary statistics table ──────────────────────────────────────────────────

def summary_stats(df: pd.DataFrame) -> dict:
    top_product = df.groupby("Product")["Sales"].sum().idxmax()
    top_region  = df.groupby("Region")["Sales"].sum().idxmax()
    return {
        "Total Records":      len(df),
        "Avg Age":            round(df[df["Customer_Age"] > 0]["Customer_Age"].mean(), 1),
        "Std Dev Age":        round(df[df["Customer_Age"] > 0]["Customer_Age"].std(), 1),
        "Records with Summary": f"{top_product} / {top_region}",
    }
