from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
RAW_PATH = DATA_DIR / "retail_eda_raw.csv"
CLEAN_PATH = DATA_DIR / "retail_eda_clean.csv"
REPORT_PATH = OUTPUT_DIR / "advanced_eda_report.html"
RANDOM_STATE = 42


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)


def generate_dataset(rows: int = 2400) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    categories = np.array(["Electronics", "Home", "Fashion", "Beauty", "Sports", "Books"])
    regions = np.array(["North", "South", "East", "West", "Central"])
    channels = np.array(["Web", "Mobile App", "Marketplace", "Store"])
    loyalty = np.array(["Bronze", "Silver", "Gold", "Platinum"])
    payment_methods = np.array(["Card", "UPI", "Wallet", "Cash", "BNPL"])

    category = rng.choice(categories, rows, p=[0.25, 0.18, 0.22, 0.13, 0.12, 0.10])
    region = rng.choice(regions, rows, p=[0.22, 0.21, 0.19, 0.20, 0.18])
    channel = rng.choice(channels, rows, p=[0.34, 0.31, 0.20, 0.15])
    loyalty_tier = rng.choice(loyalty, rows, p=[0.42, 0.31, 0.20, 0.07])
    payment_method = rng.choice(payment_methods, rows, p=[0.36, 0.28, 0.18, 0.10, 0.08])

    category_price = {
        "Electronics": 180,
        "Home": 72,
        "Fashion": 45,
        "Beauty": 32,
        "Sports": 58,
        "Books": 18,
    }
    category_margin = {
        "Electronics": 0.24,
        "Home": 0.32,
        "Fashion": 0.42,
        "Beauty": 0.47,
        "Sports": 0.35,
        "Books": 0.28,
    }
    price = np.array([category_price[c] for c in category]) * rng.lognormal(0, 0.38, rows)
    units = rng.poisson(np.where(category == "Books", 4, np.where(category == "Beauty", 3, 2)), rows) + 1
    discount = np.round(np.clip(rng.beta(2.2, 9.0, rows) + np.where(channel == "Marketplace", 0.04, 0), 0, 0.55), 3)
    shipping_days = np.clip(
        rng.normal(3.5, 1.1, rows)
        + np.where(region == "Central", -0.6, 0)
        + np.where(channel == "Marketplace", 1.2, 0),
        1,
        10,
    )
    marketing_spend = np.round(rng.gamma(3.0, 8.0, rows) + np.where(channel == "Mobile App", 7, 0), 2)
    customer_age = np.clip(rng.normal(34, 11, rows).round(), 18, 72).astype(int)
    prior_purchases = rng.poisson(np.where(loyalty_tier == "Platinum", 18, np.where(loyalty_tier == "Gold", 10, np.where(loyalty_tier == "Silver", 5, 2))), rows)
    page_views = rng.poisson(8, rows) + prior_purchases // 2 + np.where(channel == "Web", 3, 0)
    session_minutes = np.round(np.clip(rng.normal(9, 3, rows) + page_views * 0.18, 1, 40), 2)
    margin_rate = np.array([category_margin[c] for c in category]) + rng.normal(0, 0.045, rows)

    revenue = np.round(price * units * (1 - discount), 2)
    profit = np.round(revenue * margin_rate - marketing_spend - shipping_days * 1.75, 2)
    satisfaction = np.clip(
        8.4
        - discount * 0.8
        - shipping_days * 0.28
        + np.where(loyalty_tier == "Platinum", 0.7, 0)
        + np.where(channel == "Mobile App", 0.25, 0)
        + rng.normal(0, 0.75, rows),
        1,
        10,
    )
    repeat_customer = (
        prior_purchases
        + np.where(loyalty_tier == "Gold", 4, 0)
        + np.where(loyalty_tier == "Platinum", 7, 0)
        + satisfaction
        - shipping_days
        + rng.normal(0, 2, rows)
        > 9
    ).astype(int)

    order_dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, rows), unit="D")
    product_id = [
        f"{cat[:3].upper()}-{rng.integers(100, 128)}"
        for cat in category
    ]

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{200000 + i}" for i in range(rows)],
            "order_date": order_dates,
            "region": region,
            "sales_channel": channel,
            "category": category,
            "product_id": product_id,
            "loyalty_tier": loyalty_tier,
            "payment_method": payment_method,
            "customer_age": customer_age,
            "units": units,
            "unit_price": np.round(price, 2),
            "discount_rate": discount,
            "revenue": revenue,
            "profit": profit,
            "shipping_days": np.round(shipping_days, 1),
            "marketing_spend": marketing_spend,
            "page_views": page_views,
            "session_minutes": session_minutes,
            "prior_purchases": prior_purchases,
            "satisfaction_score": np.round(satisfaction, 1),
            "repeat_customer": repeat_customer,
        }
    )

    # Advanced EDA is more interesting with a few realistic messes.
    for column in ["region", "loyalty_tier", "discount_rate", "satisfaction_score", "shipping_days"]:
        df.loc[rng.choice(df.index, rows // 55, replace=False), column] = np.nan
    df.loc[rng.choice(df.index, 25, replace=False), "region"] = " south "
    df.loc[rng.choice(df.index, 20, replace=False), "sales_channel"] = "mobile app"
    df.loc[rng.choice(df.index, 10, replace=False), "unit_price"] *= 6
    df.loc[rng.choice(df.index, 8, replace=False), "shipping_days"] = 18
    duplicate_rows = df.sample(12, random_state=RANDOM_STATE)
    df = pd.concat([df, duplicate_rows], ignore_index=True)
    df.to_csv(RAW_PATH, index=False)
    return df


def clean_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.copy()
    text_columns = ["region", "sales_channel", "category", "loyalty_tier", "payment_method", "product_id"]
    duplicate_count = int(df.duplicated().sum())
    missing_before = int(df.isna().sum().sum())
    df = df.drop_duplicates()

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip().str.title()

    numeric_columns = [
        "customer_age",
        "units",
        "unit_price",
        "discount_rate",
        "revenue",
        "profit",
        "shipping_days",
        "marketing_spend",
        "page_views",
        "session_minutes",
        "prior_purchases",
        "satisfaction_score",
        "repeat_customer",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    invalid_dates = int(df["order_date"].isna().sum())
    df = df.dropna(subset=["order_date"])

    for column in ["region", "loyalty_tier"]:
        df[column] = df[column].fillna(df[column].mode().iat[0])
    for column in ["discount_rate", "satisfaction_score", "shipping_days"]:
        df[column] = df[column].fillna(df[column].median())

    cap_report = []
    for column in ["unit_price", "revenue", "profit", "shipping_days", "marketing_spend"]:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((df[column] < lower) | (df[column] > upper)).sum())
        df[column] = df[column].clip(lower, upper)
        cap_report.append({"metric": f"{column}_outliers_capped", "value": outliers})

    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    df["weekday"] = df["order_date"].dt.day_name()
    df["profit_margin"] = (df["profit"] / df["revenue"].replace(0, np.nan)).round(4)
    df["discount_band"] = pd.cut(df["discount_rate"], bins=[-0.01, 0.05, 0.15, 0.30, 1], labels=["Tiny", "Low", "Medium", "High"])
    df["customer_value_score"] = (
        stats.zscore(df["revenue"], nan_policy="omit")
        + stats.zscore(df["profit"], nan_policy="omit")
        + stats.zscore(df["prior_purchases"], nan_policy="omit")
        + stats.zscore(df["satisfaction_score"], nan_policy="omit")
    ).round(3)

    quality = pd.DataFrame(
        [
            {"metric": "raw_rows", "value": len(raw)},
            {"metric": "duplicates_removed", "value": duplicate_count},
            {"metric": "missing_values_before_cleaning", "value": missing_before},
            {"metric": "invalid_dates_removed", "value": invalid_dates},
            {"metric": "clean_rows", "value": len(df)},
            *cap_report,
        ]
    )
    df.to_csv(CLEAN_PATH, index=False)
    quality.to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)
    return df, quality


def save_fig(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=170)
    plt.close(fig)


def plot_correlation_heatmap(corr: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), labels=corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Correlation Heatmap")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, "correlation_heatmap.png")


def bar_chart(series: pd.Series, title: str, ylabel: str, filename: str, color: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    series.plot(kind="bar", ax=ax, color=color, edgecolor="#202020")
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, filename)


def line_chart(series: pd.Series, title: str, ylabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    series.plot(kind="line", marker="o", linewidth=2.5, color="#2563eb", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    save_fig(fig, filename)


def plot_distributions(df: pd.DataFrame) -> None:
    cols = ["revenue", "profit", "discount_rate", "satisfaction_score"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, col in zip(axes.ravel(), cols, strict=False):
        ax.hist(df[col].dropna(), bins=34, color="#0f766e", edgecolor="white")
        ax.set_title(col.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.25)
    save_fig(fig, "distribution_grid.png")


def plot_pareto(df: pd.DataFrame) -> None:
    product_revenue = df.groupby("product_id")["revenue"].sum().sort_values(ascending=False).head(18)
    cumulative = product_revenue.cumsum() / product_revenue.sum() * 100
    fig, ax1 = plt.subplots(figsize=(10, 5))
    product_revenue.plot(kind="bar", ax=ax1, color="#1d4ed8", edgecolor="#202020")
    ax1.set_ylabel("Revenue")
    ax1.tick_params(axis="x", rotation=55)
    ax2 = ax1.twinx()
    ax2.plot(range(len(cumulative)), cumulative.values, color="#dc2626", marker="o", linewidth=2)
    ax2.set_ylabel("Cumulative Share (%)")
    ax2.set_ylim(0, 105)
    ax1.set_title("Product Revenue Pareto")
    save_fig(fig, "product_pareto.png")


def plot_category_month_heatmap(df: pd.DataFrame) -> None:
    pivot = df.pivot_table(index="category", columns="month", values="revenue", aggfunc="sum", observed=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(pivot, cmap="YlGnBu")
    ax.set_xticks(range(len(pivot.columns)), labels=pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)), labels=pivot.index)
    ax.set_title("Monthly Revenue Heatmap by Category")
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    save_fig(fig, "category_month_heatmap.png")


def advanced_structure(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [
        "customer_age",
        "units",
        "unit_price",
        "discount_rate",
        "revenue",
        "profit",
        "shipping_days",
        "marketing_spend",
        "page_views",
        "session_minutes",
        "prior_purchases",
        "satisfaction_score",
        "profit_margin",
        "customer_value_score",
    ]
    x = df[features].replace([np.inf, -np.inf], np.nan)
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    scaled = pipeline.fit_transform(x)

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    clusters = kmeans.fit_predict(scaled)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled)
    df["eda_segment"] = [f"Segment {label + 1}" for label in clusters]
    df["pca_1"] = components[:, 0]
    df["pca_2"] = components[:, 1]

    iso = IsolationForest(contamination=0.035, random_state=RANDOM_STATE)
    anomaly_label = iso.fit_predict(scaled)
    anomaly_score = -iso.score_samples(scaled)
    df["anomaly_score"] = anomaly_score.round(4)
    df["is_anomaly"] = (anomaly_label == -1).astype(int)

    profile = (
        df.groupby("eda_segment")
        .agg(
            orders=("order_id", "count"),
            revenue=("revenue", "sum"),
            avg_profit=("profit", "mean"),
            avg_margin=("profit_margin", "mean"),
            avg_discount=("discount_rate", "mean"),
            avg_satisfaction=("satisfaction_score", "mean"),
            repeat_rate=("repeat_customer", "mean"),
            anomaly_rate=("is_anomaly", "mean"),
        )
        .round(3)
        .reset_index()
    )
    profile.to_csv(OUTPUT_DIR / "segment_profiles.csv", index=False)

    watchlist = (
        df.sort_values("anomaly_score", ascending=False)
        .head(35)[
            [
                "order_id",
                "order_date",
                "region",
                "category",
                "product_id",
                "sales_channel",
                "revenue",
                "profit",
                "discount_rate",
                "shipping_days",
                "satisfaction_score",
                "anomaly_score",
            ]
        ]
    )
    watchlist.to_csv(OUTPUT_DIR / "anomaly_watchlist.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    for segment in sorted(df["eda_segment"].unique()):
        subset = df[df["eda_segment"] == segment]
        ax.scatter(subset["pca_1"], subset["pca_2"], s=24, alpha=0.62, label=segment)
    anomalies = df[df["is_anomaly"] == 1]
    ax.scatter(anomalies["pca_1"], anomalies["pca_2"], s=55, facecolors="none", edgecolors="#dc2626", linewidths=1.4, label="Anomaly")
    ax.set_title("PCA Segment Map with Anomaly Overlay")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "pca_segments_anomalies.png")
    return profile, watchlist


def run_eda(df: pd.DataFrame) -> dict[str, object]:
    numeric_cols = [
        "customer_age",
        "units",
        "unit_price",
        "discount_rate",
        "revenue",
        "profit",
        "shipping_days",
        "marketing_spend",
        "page_views",
        "session_minutes",
        "prior_purchases",
        "satisfaction_score",
        "profit_margin",
        "customer_value_score",
    ]
    summary = df[numeric_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(3).T
    summary.to_csv(OUTPUT_DIR / "executive_summary.csv")

    corr = df[numeric_cols].corr(numeric_only=True).round(3)
    corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv")
    corr_pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .rename("correlation")
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
    )
    corr_pairs["abs_correlation"] = corr_pairs["correlation"].abs()
    strongest = corr_pairs.sort_values("abs_correlation", ascending=False).head(15)
    strongest.to_csv(OUTPUT_DIR / "strongest_correlations.csv", index=False)

    revenue_by_category = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    profit_by_region = df.groupby("region")["profit"].sum().sort_values(ascending=False)
    monthly_revenue = df.groupby("month")["revenue"].sum()
    repeat_by_loyalty = df.groupby("loyalty_tier")["repeat_customer"].mean().sort_values(ascending=False)
    discount_profit = df.groupby("discount_band", observed=False)["profit_margin"].mean().sort_index()

    bar_chart(revenue_by_category, "Revenue by Category", "Revenue", "revenue_by_category.png", "#2563eb")
    bar_chart(profit_by_region, "Profit by Region", "Profit", "profit_by_region.png", "#16a34a")
    bar_chart(repeat_by_loyalty, "Repeat Rate by Loyalty Tier", "Repeat Rate", "repeat_rate_by_loyalty.png", "#7c3aed")
    bar_chart(discount_profit, "Average Profit Margin by Discount Band", "Profit Margin", "discount_margin_lift.png", "#ea580c")
    line_chart(monthly_revenue, "Monthly Revenue Trend", "Revenue", "monthly_revenue_trend.png")
    plot_distributions(df)
    plot_correlation_heatmap(corr)
    plot_pareto(df)
    plot_category_month_heatmap(df)
    segment_profile, watchlist = advanced_structure(df)

    top_category = revenue_by_category.idxmax()
    top_region = profit_by_region.idxmax()
    strongest_row = strongest.iloc[0]
    high_discount_margin = float(discount_profit.loc["High"]) if "High" in discount_profit.index else float("nan")
    low_discount_margin = float(discount_profit.loc["Low"]) if "Low" in discount_profit.index else float("nan")

    insights = {
        "rows": int(len(df)),
        "total_revenue": float(df["revenue"].sum()),
        "total_profit": float(df["profit"].sum()),
        "average_profit_margin": float(df["profit_margin"].mean()),
        "repeat_customer_rate": float(df["repeat_customer"].mean()),
        "top_revenue_category": str(top_category),
        "top_profit_region": str(top_region),
        "strongest_correlation": {
            "feature_a": str(strongest_row["feature_a"]),
            "feature_b": str(strongest_row["feature_b"]),
            "correlation": float(strongest_row["correlation"]),
        },
        "high_vs_low_discount_margin_gap": high_discount_margin - low_discount_margin,
        "anomaly_count": int(df["is_anomaly"].sum()),
        "largest_segment": str(segment_profile.sort_values("orders", ascending=False).iloc[0]["eda_segment"]),
    }
    (OUTPUT_DIR / "insights.json").write_text(json.dumps(insights, indent=2), encoding="utf-8")
    return {
        "summary": summary,
        "strongest": strongest,
        "segment_profile": segment_profile,
        "watchlist": watchlist,
        "insights": insights,
    }


def money(value: float) -> str:
    return f"${value:,.0f}"


def table(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        frame = frame.head(max_rows)
    return frame.to_html(index=False, border=0, classes="data-table")


def build_report(quality: pd.DataFrame, artifacts: dict[str, object]) -> None:
    insights = artifacts["insights"]
    strongest = artifacts["strongest"]
    segment_profile = artifacts["segment_profile"]
    watchlist = artifacts["watchlist"]
    watchlist_display = watchlist.copy()
    numeric_watchlist_cols = watchlist_display.select_dtypes(include="number").columns
    watchlist_display[numeric_watchlist_cols] = watchlist_display[numeric_watchlist_cols].round(3)

    report = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Advanced EDA Report</title>
  <style>
    body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; color: #172026; background: #f5f7fa; }}
    header {{ background: #12263a; color: white; padding: 34px 42px; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 48px; }}
    h1, h2 {{ margin: 0 0 12px; }}
    p, li {{ line-height: 1.55; }}
    section {{ margin-top: 32px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 22px 0; }}
    .kpi {{ background: white; border: 1px solid #d7dee8; border-radius: 8px; padding: 18px; }}
    .kpi span {{ display: block; color: #52616f; font-size: 13px; margin-bottom: 8px; }}
    .kpi strong {{ font-size: 23px; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }}
    figure {{ margin: 0; background: white; border: 1px solid #d7dee8; border-radius: 8px; padding: 12px; }}
    img {{ width: 100%; height: auto; display: block; }}
    .data-table {{ border-collapse: collapse; width: 100%; background: white; margin-top: 12px; }}
    .data-table th, .data-table td {{ border: 1px solid #d7dee8; padding: 9px 10px; text-align: left; font-size: 14px; }}
    .data-table th {{ background: #edf2f7; }}
    code {{ background: #e8edf4; padding: 2px 5px; border-radius: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>Advanced Exploratory Data Analysis</h1>
    <p>Pattern discovery, segment analysis, anomaly detection, and structured insight storytelling for retail commerce data.</p>
  </header>
  <main>
    <div class="kpis">
      <div class="kpi"><span>Clean Rows</span><strong>{insights["rows"]:,}</strong></div>
      <div class="kpi"><span>Total Revenue</span><strong>{html.escape(money(insights["total_revenue"]))}</strong></div>
      <div class="kpi"><span>Total Profit</span><strong>{html.escape(money(insights["total_profit"]))}</strong></div>
      <div class="kpi"><span>Repeat Rate</span><strong>{insights["repeat_customer_rate"]:.1%}</strong></div>
      <div class="kpi"><span>Top Category</span><strong>{html.escape(insights["top_revenue_category"])}</strong></div>
      <div class="kpi"><span>Anomalies</span><strong>{insights["anomaly_count"]}</strong></div>
    </div>

    <section>
      <h2>Executive Insights</h2>
      <ul>
        <li><strong>{html.escape(insights["top_revenue_category"])}</strong> is the strongest revenue category.</li>
        <li><strong>{html.escape(insights["top_profit_region"])}</strong> leads regional profitability.</li>
        <li>The strongest numeric relationship is <strong>{html.escape(insights["strongest_correlation"]["feature_a"])}</strong> vs <strong>{html.escape(insights["strongest_correlation"]["feature_b"])}</strong> with correlation <strong>{insights["strongest_correlation"]["correlation"]:.3f}</strong>.</li>
        <li><strong>{html.escape(insights["largest_segment"])}</strong> is the largest behavioral segment found by clustering.</li>
        <li>The anomaly watchlist flags unusual transactions for audit or business review.</li>
      </ul>
    </section>

    <section>
      <h2>Data Quality Audit</h2>
      <p>The pipeline intentionally starts with duplicate rows, missing values, inconsistent category casing, and extreme values, then records every major cleanup action.</p>
      {table(quality)}
    </section>

    <section>
      <h2>Visual Analysis Board</h2>
      <div class="charts">
        <figure><img src="monthly_revenue_trend.png" alt="Monthly revenue trend"></figure>
        <figure><img src="revenue_by_category.png" alt="Revenue by category"></figure>
        <figure><img src="profit_by_region.png" alt="Profit by region"></figure>
        <figure><img src="repeat_rate_by_loyalty.png" alt="Repeat rate by loyalty tier"></figure>
        <figure><img src="discount_margin_lift.png" alt="Profit margin by discount band"></figure>
        <figure><img src="distribution_grid.png" alt="Distribution grid"></figure>
        <figure><img src="correlation_heatmap.png" alt="Correlation heatmap"></figure>
        <figure><img src="product_pareto.png" alt="Product Pareto chart"></figure>
        <figure><img src="category_month_heatmap.png" alt="Category month heatmap"></figure>
        <figure><img src="pca_segments_anomalies.png" alt="PCA segment map"></figure>
      </div>
    </section>

    <section>
      <h2>Strongest Correlations</h2>
      {table(strongest.round(3), 10)}
    </section>

    <section>
      <h2>Customer Segments</h2>
      {table(segment_profile.round(3))}
    </section>

    <section>
      <h2>Anomaly Watchlist</h2>
      {table(watchlist_display, 12)}
    </section>
  </main>
</body>
</html>
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    raw = generate_dataset()
    clean, quality = clean_dataset(raw)
    artifacts = run_eda(clean)
    build_report(quality, artifacts)
    clean.to_csv(CLEAN_PATH, index=False)
    print(f"Raw data: {RAW_PATH}")
    print(f"Clean data: {CLEAN_PATH}")
    print(f"HTML report: {REPORT_PATH}")
    print(f"Insights: {OUTPUT_DIR / 'insights.json'}")


if __name__ == "__main__":
    main()
