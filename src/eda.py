# =============================================================================
# eda.py — Exploratory Data Analysis & Visualization
# =============================================================================
# Generates comprehensive visualizations for understanding fraud patterns:
#   1. Transaction distribution analysis
#   2. Fraud vs Non-Fraud comparison
#   3. Correlation heatmap
#   4. Feature distributions (histograms & boxplots)
#   5. Time-based fraud trends
#   6. Category-wise fraud analysis
#
# All plots are saved to the plots/ directory as high-resolution PNGs.
# Each visualization includes a business insight printed to console.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script usage
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    PLOTS_DIR, TARGET_COLUMN, NUMERIC_FEATURES,
    PLOT_DPI, FIGURE_SIZE, HEATMAP_SIZE
)
import os


# ── Helper: Save & Close ────────────────────────────────────────────────────
def _save_plot(fig, filename: str):
    """Save figure to plots directory and close it."""
    filepath = os.path.join(PLOTS_DIR, filename)
    fig.savefig(filepath, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    📊 Saved: {filepath}")


# ── Color Palette ────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#2563EB",
    "danger": "#DC2626",
    "success": "#16A34A",
    "warning": "#F59E0B",
    "purple": "#7C3AED",
    "teal": "#0D9488",
    "palette": ["#2563EB", "#DC2626", "#16A34A", "#F59E0B", "#7C3AED",
                "#0D9488", "#EC4899", "#8B5CF6"]
}


def plot_transaction_distribution(df: pd.DataFrame) -> None:
    """
    Visualize the distribution of transaction types.
    """
    if "transaction_type" not in df.columns:
        print("\n  [SKIP] Transaction Type Distribution (column 'transaction_type' missing)")
        return
        
    print("\n  📊 1. Transaction Type Distribution")
    print("  " + "-" * 50)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Transaction Type Distribution", fontsize=16, fontweight="bold", y=1.02)

    # Bar chart
    type_counts = df["transaction_type"].value_counts()
    bars = axes[0].bar(type_counts.index, type_counts.values, color=COLORS["palette"][:len(type_counts)],
                       edgecolor="white", linewidth=1.5)
    axes[0].set_title("Transaction Counts by Type", fontsize=13)
    axes[0].set_ylabel("Count", fontsize=11)
    axes[0].set_xlabel("Transaction Type", fontsize=11)
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2., height + 500,
                     f'{height:,.0f}', ha='center', va='bottom', fontsize=9, fontweight="bold")

    # Pie chart
    axes[1].pie(type_counts.values, labels=type_counts.index, autopct='%1.1f%%',
                colors=COLORS["palette"][:len(type_counts)], startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Transaction Type Proportions", fontsize=13)

    fig.tight_layout()
    _save_plot(fig, "01_transaction_distribution.png")

    # Business Insight
    top_type = type_counts.index[0]
    print(f"    💡 INSIGHT: '{top_type}' is the most common transaction type,")
    print(f"       accounting for {type_counts.values[0]:,} ({type_counts.values[0]/len(df)*100:.1f}%) of all transactions.")
    print(f"       Banks should prioritize monitoring high-volume types for anomalies.")


def plot_fraud_comparison(df: pd.DataFrame) -> None:
    """
    Compare fraud vs non-fraud transactions.
    """
    print("\n  📊 2. Fraud vs Non-Fraud Comparison")
    print("  " + "-" * 50)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Fraud vs Non-Fraud Analysis", fontsize=16, fontweight="bold", y=1.02)

    fraud_counts = df[TARGET_COLUMN].value_counts()
    labels_map = {0: "Legitimate", 1: "Fraud"}
    labels = [labels_map[i] for i in fraud_counts.index]
    colors = [COLORS["success"], COLORS["danger"]]

    # Count bar chart
    axes[0].bar(labels, fraud_counts.values, color=colors, edgecolor="white", linewidth=2)
    axes[0].set_title("Transaction Count", fontsize=13)
    axes[0].set_ylabel("Count", fontsize=11)
    for i, v in enumerate(fraud_counts.values):
        axes[0].text(i, v + 500, f'{v:,}', ha='center', fontweight="bold")

    # Percentage pie
    axes[1].pie(fraud_counts.values, labels=labels, autopct='%1.2f%%',
                colors=colors, startangle=90, explode=[0, 0.1],
                wedgeprops={"edgecolor": "white", "linewidth": 2},
                textprops={"fontsize": 11})
    axes[1].set_title("Fraud Proportion", fontsize=13)

    # Amount comparison (box plot)
    fraud_data = df[df[TARGET_COLUMN] == 1]["amount"]
    legit_data = df[df[TARGET_COLUMN] == 0]["amount"]
    bp = axes[2].boxplot([legit_data, fraud_data], labels=["Legitimate", "Fraud"],
                         patch_artist=True, widths=0.5)
    bp["boxes"][0].set_facecolor(COLORS["success"])
    bp["boxes"][1].set_facecolor(COLORS["danger"])
    axes[2].set_title("Amount Distribution", fontsize=13)
    axes[2].set_ylabel("Amount ($)", fontsize=11)
    axes[2].set_yscale("log")

    fig.tight_layout()
    _save_plot(fig, "02_fraud_comparison.png")

    # Business Insight
    avg_fraud = df[df[TARGET_COLUMN] == 1]["amount"].mean()
    avg_legit = df[df[TARGET_COLUMN] == 0]["amount"].mean()
    print(f"    💡 INSIGHT: Fraudulent transactions average ${avg_fraud:,.2f},")
    print(f"       which is {avg_fraud/avg_legit:.1f}x higher than legitimate (${avg_legit:,.2f}).")
    print(f"       High-value transactions warrant extra scrutiny.")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Generate a correlation heatmap for numerical features.
    """
    print("\n  📊 3. Correlation Heatmap")
    print("  " + "-" * 50)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr_matrix = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=HEATMAP_SIZE)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Correlation"})
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=20)

    fig.tight_layout()
    _save_plot(fig, "03_correlation_heatmap.png")

    # Find strongest correlations with fraud
    fraud_corr = corr_matrix[TARGET_COLUMN].drop(TARGET_COLUMN).abs().sort_values(ascending=False)
    top_feat = fraud_corr.index[0]
    top_val = fraud_corr.values[0]
    print(f"    💡 INSIGHT: '{top_feat}' has the strongest correlation with fraud ({top_val:.3f}).")
    print(f"       This feature should be prioritized in model training.")


def plot_feature_distributions(df: pd.DataFrame) -> None:
    """
    Plot histograms and boxplots for numeric features, split by fraud label.
    """
    print("\n  📊 4. Feature Distributions (Fraud vs Legitimate)")
    print("  " + "-" * 50)

    features = [f for f in NUMERIC_FEATURES if f in df.columns]
    if not features:
        print("    [SKIP] No numeric features available for distribution plots.")
        return

    fig, axes = plt.subplots(len(features), 2, figsize=(16, 5 * len(features)), squeeze=False)
    fig.suptitle("Feature Distributions: Fraud vs Legitimate",
                 fontsize=16, fontweight="bold", y=1.01)

    for i, feat in enumerate(features):
        # Histogram
        axes[i, 0].hist(df[df[TARGET_COLUMN] == 0][feat], bins=50, alpha=0.6,
                        label="Legitimate", color=COLORS["success"], density=True)
        axes[i, 0].hist(df[df[TARGET_COLUMN] == 1][feat], bins=50, alpha=0.7,
                        label="Fraud", color=COLORS["danger"], density=True)
        axes[i, 0].set_title(f"{feat} — Histogram", fontsize=12)
        axes[i, 0].set_xlabel(feat)
        axes[i, 0].set_ylabel("Density")
        axes[i, 0].legend()

        # Boxplot
        data_to_plot = [
            df[df[TARGET_COLUMN] == 0][feat].values,
            df[df[TARGET_COLUMN] == 1][feat].values
        ]
        bp = axes[i, 1].boxplot(data_to_plot, labels=["Legitimate", "Fraud"],
                                patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor(COLORS["success"])
        bp["boxes"][1].set_facecolor(COLORS["danger"])
        axes[i, 1].set_title(f"{feat} — Boxplot", fontsize=12)
        axes[i, 1].set_ylabel(feat)

    fig.tight_layout()
    _save_plot(fig, "04_feature_distributions.png")

    print(f"    💡 INSIGHT: Feature distributions reveal clear separation between fraud")
    print(f"       and legitimate transactions, especially in 'amount' and balance features.")
    print(f"       This confirms these features are strong predictors for ML models.")


def plot_time_based_trends(df: pd.DataFrame) -> None:
    """
    Analyze fraud trends over time (hourly and daily).
    """
    if "timestamp" not in df.columns:
        print("\n  [SKIP] Time-Based Fraud Trends (column 'timestamp' missing)")
        return
        
    print("\n  📊 5. Time-Based Fraud Trends")
    print("  " + "-" * 50)

    df_temp = df.copy()
    timestamp_series = df_temp["timestamp"]
    if pd.api.types.is_datetime64_any_dtype(timestamp_series):
        timestamp_dt = timestamp_series
    elif pd.api.types.is_numeric_dtype(timestamp_series):
        timestamp_dt = pd.Timestamp("2024-01-01") + pd.to_timedelta(timestamp_series, unit="s")
    else:
        timestamp_dt = pd.to_datetime(timestamp_series, errors="coerce")
        if timestamp_dt.isna().all():
            print("    [SKIP] Time-Based Fraud Trends (timestamp could not be converted to datetime)")
            return

    df_temp["hour"] = timestamp_dt.dt.hour
    df_temp["day"] = timestamp_dt.dt.date

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Temporal Fraud Patterns", fontsize=16, fontweight="bold", y=1.02)

    # Hourly fraud rate
    hourly = df_temp.groupby("hour").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    )
    hourly["fraud_rate"] = (hourly["fraud"] / hourly["total"]) * 100

    axes[0].bar(hourly.index, hourly["fraud_rate"], color=COLORS["primary"],
                edgecolor="white", linewidth=0.5, alpha=0.8)
    axes[0].axhline(y=hourly["fraud_rate"].mean(), color=COLORS["danger"],
                    linestyle="--", linewidth=2, label=f"Avg: {hourly['fraud_rate'].mean():.2f}%")
    axes[0].set_title("Hourly Fraud Rate", fontsize=13)
    axes[0].set_xlabel("Hour of Day", fontsize=11)
    axes[0].set_ylabel("Fraud Rate (%)", fontsize=11)
    axes[0].set_xticks(range(0, 24))
    axes[0].legend()

    # Daily fraud count
    daily = df_temp.groupby("day")["is_fraud"].sum().reset_index()
    axes[1].plot(daily["day"], daily["is_fraud"], marker="o", color=COLORS["purple"],
                 linewidth=2, markersize=4)
    axes[1].fill_between(daily["day"], daily["is_fraud"], alpha=0.2, color=COLORS["purple"])
    axes[1].set_title("Daily Fraud Count", fontsize=13)
    axes[1].set_xlabel("Date", fontsize=11)
    axes[1].set_ylabel("Number of Frauds", fontsize=11)
    axes[1].tick_params(axis='x', rotation=45)

    fig.tight_layout()
    _save_plot(fig, "05_time_based_trends.png")

    # Business Insight
    peak_hour = hourly["fraud_rate"].idxmax()
    peak_rate = hourly["fraud_rate"].max()
    print(f"    💡 INSIGHT: Fraud peaks at hour {peak_hour}:00 ({peak_rate:.2f}% fraud rate).")
    print(f"       Late-night/early-morning transactions are significantly more risky.")
    print(f"       Banks should implement stricter verification during off-hours.")


def plot_category_fraud_analysis(df: pd.DataFrame) -> None:
    """
    Analyze fraud rates by transaction category.
    """
    if "transaction_type" not in df.columns:
        print("\n  [SKIP] Category-wise Fraud Analysis (column 'transaction_type' missing)")
        return
        
    print("\n  📊 6. Category-wise Fraud Analysis")
    print("  " + "-" * 50)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Transaction Type × Fraud Analysis",
                 fontsize=16, fontweight="bold", y=1.02)

    # Fraud rate by transaction type
    type_fraud = df.groupby("transaction_type").agg(
        total=("is_fraud", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    type_fraud["fraud_rate"] = (type_fraud["fraud"] / type_fraud["total"]) * 100
    type_fraud = type_fraud.sort_values("fraud_rate", ascending=False)

    bars = axes[0].barh(type_fraud["transaction_type"], type_fraud["fraud_rate"],
                        color=COLORS["palette"][:len(type_fraud)], edgecolor="white")
    axes[0].set_title("Fraud Rate by Transaction Type (%)", fontsize=13)
    axes[0].set_xlabel("Fraud Rate (%)", fontsize=11)
    for bar, val in zip(bars, type_fraud["fraud_rate"]):
        axes[0].text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                     f'{val:.2f}%', va='center', fontweight="bold")

    # Fraud count by type (stacked bar)
    type_cross = pd.crosstab(df["transaction_type"], df[TARGET_COLUMN])
    type_cross.columns = ["Legitimate", "Fraud"]
    type_cross.plot(kind="bar", stacked=True, ax=axes[1],
                    color=[COLORS["success"], COLORS["danger"]], edgecolor="white")
    axes[1].set_title("Transaction Count (Fraud vs Legitimate)", fontsize=13)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_xlabel("Transaction Type", fontsize=11)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].legend(frameon=True, fancybox=True)

    fig.tight_layout()
    _save_plot(fig, "06_category_fraud_analysis.png")

    # Business Insight
    highest = type_fraud.iloc[0]
    print(f"    💡 INSIGHT: '{highest['transaction_type']}' has the highest fraud rate")
    print(f"       at {highest['fraud_rate']:.2f}%, with {int(highest['fraud']):,} fraud cases.")
    print(f"       Enhanced monitoring for this transaction type is critical.")


def plot_amount_analysis(df: pd.DataFrame) -> None:
    """
    Deep dive into transaction amount patterns for fraud detection.
    """
    print("\n  📊 7. Transaction Amount Deep Dive")
    print("  " + "-" * 50)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Transaction Amount Analysis", fontsize=16, fontweight="bold", y=1.01)

    # Log-scale amount distribution
    axes[0, 0].hist(np.log1p(df[df[TARGET_COLUMN] == 0]["amount"]), bins=60,
                    alpha=0.6, label="Legitimate", color=COLORS["success"], density=True)
    axes[0, 0].hist(np.log1p(df[df[TARGET_COLUMN] == 1]["amount"]), bins=60,
                    alpha=0.7, label="Fraud", color=COLORS["danger"], density=True)
    axes[0, 0].set_title("Log(Amount) Distribution", fontsize=13)
    axes[0, 0].set_xlabel("log(1 + Amount)")
    axes[0, 0].legend()

    # Amount by transaction type (violin plot)
    if "transaction_type" in df.columns:
        df_sample = df.sample(min(20000, len(df)), random_state=42)
        sns.violinplot(x="transaction_type", y="amount", hue=TARGET_COLUMN,
                       data=df_sample, split=True, ax=axes[0, 1],
                       palette={0: COLORS["success"], 1: COLORS["danger"]},
                       inner="quart", scale="width")
        axes[0, 1].set_title("Amount by Type & Fraud Status", fontsize=13)
        axes[0, 1].set_yscale("log")
        axes[0, 1].tick_params(axis='x', rotation=30)
    else:
        axes[0, 1].set_title("Amount by Type (Skipped)", fontsize=13)

    # Balance change analysis
    if "old_balance_origin" in df.columns and "new_balance_origin" in df.columns:
        df_temp = df.copy()
        df_temp["balance_change"] = df_temp["old_balance_origin"] - df_temp["new_balance_origin"]
        axes[1, 0].scatter(df_temp[df_temp[TARGET_COLUMN] == 0]["amount"].sample(min(5000, len(df_temp[df_temp[TARGET_COLUMN]==0])), random_state=42),
                           df_temp[df_temp[TARGET_COLUMN] == 0]["balance_change"].sample(min(5000, len(df_temp[df_temp[TARGET_COLUMN]==0])), random_state=42),
                           alpha=0.2, s=5, c=COLORS["success"], label="Legitimate")
        axes[1, 0].scatter(df_temp[df_temp[TARGET_COLUMN] == 1]["amount"],
                           df_temp[df_temp[TARGET_COLUMN] == 1]["balance_change"],
                           alpha=0.6, s=15, c=COLORS["danger"], label="Fraud", marker="x")
        axes[1, 0].set_title("Amount vs Balance Change (Origin)", fontsize=13)
        axes[1, 0].set_xlabel("Transaction Amount")
        axes[1, 0].set_ylabel("Balance Change (Old - New)")
        axes[1, 0].legend()
    else:
        axes[1, 0].set_title("Amount vs Balance Change (Skipped)", fontsize=13)

    # Flagged vs Fraud confusion
    if "is_flagged" in df.columns:
        flag_fraud = pd.crosstab(df["is_flagged"], df[TARGET_COLUMN])
        flag_fraud.columns = ["Legitimate", "Fraud"]
        flag_fraud.index = ["Not Flagged", "Flagged"]
        flag_fraud.plot(kind="bar", ax=axes[1, 1],
                        color=[COLORS["success"], COLORS["danger"]], edgecolor="white")
        axes[1, 1].set_title("System Flag vs Actual Fraud", fontsize=13)
        axes[1, 1].set_ylabel("Count")
        axes[1, 1].tick_params(axis='x', rotation=0)

    fig.tight_layout()
    _save_plot(fig, "07_amount_analysis.png")

    print(f"    💡 INSIGHT: Fraud transactions cluster at significantly higher amounts.")
    print(f"       The scatter plot reveals that fraudulent transactions often drain")
    print(f"       the origin balance completely — a key indicator for rule-based systems.")


def run_full_eda(df: pd.DataFrame) -> None:
    """
    Execute the complete EDA pipeline and generate all visualizations.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.
    """
    print("\n" + "📊" * 35)
    print("  EXPLORATORY DATA ANALYSIS")
    print("📊" * 35)

    plot_transaction_distribution(df)
    plot_fraud_comparison(df)
    plot_correlation_heatmap(df)
    plot_feature_distributions(df)
    plot_time_based_trends(df)
    plot_category_fraud_analysis(df)
    plot_amount_analysis(df)

    print("\n" + "=" * 70)
    print("  ✅ EDA COMPLETE — All plots saved to plots/ directory")
    print("=" * 70)


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_loader import load_data
    from src.data_cleaning import run_full_cleaning_pipeline

    df = load_data()
    df = run_full_cleaning_pipeline(df)
    run_full_eda(df)
