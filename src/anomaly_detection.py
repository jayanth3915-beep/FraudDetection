# =============================================================================
# anomaly_detection.py — Unsupervised Anomaly Detection
# =============================================================================
# Implements unsupervised anomaly detection methods for fraud detection:
#   1. Isolation Forest — Isolates anomalies using random trees
#   2. Local Outlier Factor (LOF) — Detects local density deviations
#
# Compares anomaly detection results with supervised learning models.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import os
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    PLOTS_DIR, PLOT_DPI, TARGET_COLUMN,
    ISOLATION_FOREST_CONTAMINATION, LOF_CONTAMINATION, RANDOM_SEED
)


def run_isolation_forest(
    X: pd.DataFrame,
    y: pd.Series,
    contamination: float = ISOLATION_FOREST_CONTAMINATION
) -> dict:
    """
    Apply Isolation Forest for anomaly-based fraud detection.

    How It Works:
    - Isolation Forest isolates observations by randomly selecting a feature
      and randomly selecting a split value between the min/max of that feature.
    - Anomalies (fraud) require fewer splits to be isolated → shorter path length.
    - Normal transactions are deeply embedded in the data and need more splits.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        True labels.
    contamination : float
        Expected proportion of anomalies (fraud rate).

    Returns
    -------
    dict
        Results including predictions, metrics, and the model.
    """
    print("\n" + "=" * 70)
    print("  ISOLATION FOREST — Anomaly Detection")
    print("=" * 70)

    print(f"\n  How Isolation Forest Works:")
    print(f"  • Builds random trees that recursively partition data")
    print(f"  • Anomalies (fraud) are isolated in fewer splits")
    print(f"  • Contamination parameter: {contamination} (~{contamination*100:.1f}% anomalies)")

    # Fit Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=0
    )

    # Predict: -1 = anomaly (fraud), 1 = normal
    y_pred_raw = iso_forest.fit_predict(X)

    # Convert to 0/1 (0=normal, 1=fraud) to match our labeling
    y_pred = np.where(y_pred_raw == -1, 1, 0)

    # Anomaly scores (lower = more anomalous)
    anomaly_scores = iso_forest.decision_function(X)

    # Calculate metrics
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)

    print(f"\n  Results:")
    print(f"  {'—'*40}")
    print(f"  Anomalies detected : {y_pred.sum():,}")
    print(f"  Actual fraud       : {y.sum():,}")
    print(f"  Precision          : {precision:.4f}")
    print(f"  Recall             : {recall:.4f}")
    print(f"  F1 Score           : {f1:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y, y_pred,
                                 target_names=["Normal", "Anomaly/Fraud"],
                                 digits=4))

    print("=" * 70)

    return {
        "model": iso_forest,
        "predictions": y_pred,
        "anomaly_scores": anomaly_scores,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def run_local_outlier_factor(
    X: pd.DataFrame,
    y: pd.Series,
    contamination: float = LOF_CONTAMINATION
) -> dict:
    """
    Apply Local Outlier Factor (LOF) for anomaly-based fraud detection.

    How It Works:
    - LOF measures the local density of a data point compared to its neighbors.
    - Points with significantly lower density than neighbors are anomalies.
    - This captures fraud that may look normal globally but is unusual locally.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        True labels.
    contamination : float
        Expected proportion of anomalies.

    Returns
    -------
    dict
        Results including predictions and metrics.
    """
    print("\n" + "=" * 70)
    print("  LOCAL OUTLIER FACTOR (LOF) — Anomaly Detection")
    print("=" * 70)

    print(f"\n  How LOF Works:")
    print(f"  • Computes the local density of each point relative to neighbors")
    print(f"  • Points in sparse regions (low density) are flagged as anomalies")
    print(f"  • Particularly good at detecting fraud in clustered data")

    # Fit LOF (uses novelty=False for unsupervised)
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=contamination,
        metric="euclidean",
        n_jobs=-1
    )

    # Predict
    y_pred_raw = lof.fit_predict(X)
    y_pred = np.where(y_pred_raw == -1, 1, 0)

    # LOF scores
    lof_scores = -lof.negative_outlier_factor_

    # Metrics
    precision = precision_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)

    print(f"\n  Results:")
    print(f"  {'—'*40}")
    print(f"  Anomalies detected : {y_pred.sum():,}")
    print(f"  Actual fraud       : {y.sum():,}")
    print(f"  Precision          : {precision:.4f}")
    print(f"  Recall             : {recall:.4f}")
    print(f"  F1 Score           : {f1:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y, y_pred,
                                 target_names=["Normal", "Anomaly/Fraud"],
                                 digits=4))

    print("=" * 70)

    return {
        "model": lof,
        "predictions": y_pred,
        "lof_scores": lof_scores,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def compare_with_supervised(
    anomaly_results: dict,
    supervised_metrics: pd.DataFrame
) -> pd.DataFrame:
    """
    Compare anomaly detection results with supervised learning models.

    Parameters
    ----------
    anomaly_results : dict
        Results from anomaly detection methods.
    supervised_metrics : pd.DataFrame
        Metrics from supervised models.

    Returns
    -------
    pd.DataFrame
        Combined comparison table.
    """
    print("\n" + "=" * 70)
    print("  ANOMALY DETECTION vs SUPERVISED LEARNING — Comparison")
    print("=" * 70)

    # Build anomaly detection rows
    anomaly_rows = []
    for name, result in anomaly_results.items():
        anomaly_rows.append({
            "Model": name,
            "Phase": "Unsupervised",
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1 Score": result["f1"]
        })

    anomaly_df = pd.DataFrame(anomaly_rows)

    # Combine with supervised
    supervised_subset = supervised_metrics[["Model", "Phase", "Precision", "Recall", "F1 Score"]].copy()
    combined = pd.concat([supervised_subset, anomaly_df], ignore_index=True)

    print("\n  📊 FULL COMPARISON TABLE:")
    print("  " + "-" * 75)
    print(combined.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("  " + "-" * 75)

    print("\n  KEY OBSERVATIONS:")
    print("  • Supervised models (especially with SMOTE) generally outperform unsupervised")
    print("  • Isolation Forest captures broad anomalies but may miss subtle fraud patterns")
    print("  • LOF is sensitive to local density — good for cluster-based fraud")
    print("  • Unsupervised methods are valuable when labeled data is unavailable")
    print("  • Best approach: Combine supervised predictions with anomaly scores")

    return combined


def plot_anomaly_results(
    X: pd.DataFrame,
    y: pd.Series,
    anomaly_results: dict
) -> None:
    """
    Visualize anomaly detection results.

    Parameters
    ----------
    X : Feature matrix.
    y : True labels.
    anomaly_results : Results dictionary.
    """
    print("\n  📊 Generating anomaly detection plots...")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Anomaly Detection Results", fontsize=16, fontweight="bold", y=1.02)

    # Plot 1: Isolation Forest scores
    if "Isolation Forest" in anomaly_results:
        scores = anomaly_results["Isolation Forest"]["anomaly_scores"]
        axes[0].hist(scores[y == 0], bins=50, alpha=0.6, label="Normal",
                     color="#16A34A", density=True)
        axes[0].hist(scores[y == 1], bins=50, alpha=0.7, label="Fraud",
                     color="#DC2626", density=True)
        axes[0].set_title("Isolation Forest — Anomaly Score Distribution", fontsize=12)
        axes[0].set_xlabel("Anomaly Score")
        axes[0].set_ylabel("Density")
        axes[0].legend()

    # Plot 2: Comparison bar chart
    model_names = []
    precisions = []
    recalls = []
    f1s = []
    for name, result in anomaly_results.items():
        model_names.append(name)
        precisions.append(result["precision"])
        recalls.append(result["recall"])
        f1s.append(result["f1"])

    x = np.arange(len(model_names))
    width = 0.25
    axes[1].bar(x - width, precisions, width, label="Precision", color="#2563EB")
    axes[1].bar(x, recalls, width, label="Recall", color="#DC2626")
    axes[1].bar(x + width, f1s, width, label="F1 Score", color="#7C3AED")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(model_names, rotation=15)
    axes[1].set_title("Anomaly Detection — Metrics Comparison", fontsize=12)
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    fig.tight_layout()
    filepath = os.path.join(PLOTS_DIR, "11_anomaly_detection.png")
    fig.savefig(filepath, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    📊 Saved: {filepath}")


def run_anomaly_detection_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    supervised_metrics: pd.DataFrame = None
) -> dict:
    """
    Execute the complete anomaly detection pipeline.

    Parameters
    ----------
    X : Feature matrix (test set or full data).
    y : True labels.
    supervised_metrics : Metrics from supervised models (for comparison).

    Returns
    -------
    dict
        Anomaly detection results.
    """
    print("\n" + "🔍" * 35)
    print("  ANOMALY DETECTION PIPELINE")
    print("🔍" * 35)

    results = {}

    # 1. Isolation Forest
    iso_results = run_isolation_forest(X, y)
    results["Isolation Forest"] = iso_results

    # 2. Local Outlier Factor
    lof_results = run_local_outlier_factor(X, y)
    results["Local Outlier Factor"] = lof_results

    # 3. Plot results
    plot_anomaly_results(X, y, results)

    # 4. Compare with supervised (if available)
    if supervised_metrics is not None:
        compare_with_supervised(results, supervised_metrics)

    print("\n" + "=" * 70)
    print("  ✅ ANOMALY DETECTION COMPLETE")
    print("=" * 70)

    return results


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("  Run this module through main.py for the full pipeline.")
