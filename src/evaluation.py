# =============================================================================
# evaluation.py — Model Evaluation & Performance Comparison
# =============================================================================
# Comprehensive evaluation of all trained models using:
#   - Accuracy, Precision, Recall, F1-Score, ROC-AUC
#   - Confusion Matrix visualizations
#   - ROC Curve overlay
#   - Before vs After SMOTE comparison
#   - Explanation of why Recall > Accuracy for fraud detection
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import os
from src.config import PLOTS_DIR, PLOT_DPI


# ── Color Palette ────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "Logistic Regression": "#2563EB",
    "Decision Tree": "#16A34A",
    "Random Forest": "#7C3AED",
    "XGBoost": "#DC2626"
}


def calculate_metrics(y_true, y_pred, y_prob=None) -> dict:
    """
    Calculate all classification metrics for a single model.

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    y_prob : array-like, optional
        Predicted probabilities for the positive class.

    Returns
    -------
    dict
        Dictionary of metric names and values.
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_prob is not None:
        metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
    else:
        metrics["ROC-AUC"] = None

    return metrics


def evaluate_all_models(
    y_test: pd.Series,
    model_results: dict,
    label: str = "Baseline"
) -> pd.DataFrame:
    """
    Evaluate all models and create a comparison table.

    Parameters
    ----------
    y_test : pd.Series
        True test labels.
    model_results : dict
        Results from train_models().
    label : str
        Label for this evaluation (e.g., "Baseline", "SMOTE").

    Returns
    -------
    pd.DataFrame
        Metrics comparison table.
    """
    print(f"\n" + "=" * 70)
    print(f"  MODEL EVALUATION — {label}")
    print("=" * 70)

    all_metrics = []

    for name, result in model_results.items():
        y_pred = result["predictions"]
        y_prob = result.get("probabilities")

        metrics = calculate_metrics(y_test, y_pred, y_prob)
        metrics["Model"] = name
        metrics["Phase"] = label
        all_metrics.append(metrics)

        # Print classification report
        print(f"\n  ── {name} ──")
        print(classification_report(y_test, y_pred,
                                     target_names=["Legitimate", "Fraud"],
                                     digits=4))

    metrics_df = pd.DataFrame(all_metrics)
    cols = ["Model", "Phase", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    metrics_df = metrics_df[cols]

    print("\n  📊 PERFORMANCE COMPARISON TABLE:")
    print("  " + "-" * 80)
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}" if x else "N/A"))
    print("  " + "-" * 80)

    # Highlight best model
    best_idx = metrics_df["F1 Score"].idxmax()
    best_model = metrics_df.loc[best_idx, "Model"]
    best_f1 = metrics_df.loc[best_idx, "F1 Score"]
    print(f"\n  🏆 Best Model ({label}): {best_model} (F1 Score: {best_f1:.4f})")

    return metrics_df


def plot_confusion_matrices(
    y_test: pd.Series,
    model_results: dict,
    label: str = "Baseline"
) -> None:
    """
    Plot confusion matrices for all models in a grid.

    Parameters
    ----------
    y_test : True labels.
    model_results : Model results dictionary.
    label : Phase label.
    """
    print(f"\n  📊 Generating confusion matrix plots ({label})...")

    n_models = len(model_results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    fig.suptitle(f"Confusion Matrices — {label}", fontsize=16, fontweight="bold", y=1.05)

    if n_models == 1:
        axes = [axes]

    for ax, (name, result) in zip(axes, model_results.items()):
        cm = confusion_matrix(y_test, result["predictions"])
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax,
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"],
                    cbar=False, annot_kws={"size": 14, "fontweight": "bold"})
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")

        # Add color for misclassifications
        tn, fp, fn, tp = cm.ravel()
        ax.text(0.5, -0.15, f"FP:{fp:,} | FN:{fn:,}", transform=ax.transAxes,
                ha='center', fontsize=9, color='gray')

    fig.tight_layout()
    filename = f"08_confusion_matrix_{label.lower().replace(' ', '_')}.png"
    filepath = os.path.join(PLOTS_DIR, filename)
    fig.savefig(filepath, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    📊 Saved: {filepath}")


def plot_roc_curves(
    y_test: pd.Series,
    model_results: dict,
    label: str = "Baseline"
) -> None:
    """
    Plot ROC curves for all models on a single axis.

    Parameters
    ----------
    y_test : True labels.
    model_results : Model results dictionary.
    label : Phase label.
    """
    print(f"\n  📊 Generating ROC curve plot ({label})...")

    fig, ax = plt.subplots(figsize=(10, 8))

    for name, result in model_results.items():
        y_prob = result.get("probabilities")
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc_score = roc_auc_score(y_test, y_prob)
            color = MODEL_COLORS.get(name, "#888888")
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.4f})",
                    linewidth=2.5, color=color)

    # Diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label="Random (AUC=0.5)")

    ax.set_title(f"ROC Curves — {label}", fontsize=16, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax.legend(loc="lower right", fontsize=11, frameon=True, fancybox=True)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)

    filename = f"09_roc_curves_{label.lower().replace(' ', '_')}.png"
    filepath = os.path.join(PLOTS_DIR, filename)
    fig.savefig(filepath, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    📊 Saved: {filepath}")


def plot_metrics_comparison(
    baseline_metrics: pd.DataFrame,
    smote_metrics: pd.DataFrame
) -> None:
    """
    Plot side-by-side comparison of model performance before and after SMOTE.
    """
    print("\n  📊 Generating before/after SMOTE comparison...")

    combined = pd.concat([baseline_metrics, smote_metrics], ignore_index=True)

    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    fig, axes = plt.subplots(1, len(metric_names), figsize=(22, 5))
    fig.suptitle("Model Performance: Before vs After SMOTE",
                 fontsize=16, fontweight="bold", y=1.05)

    for ax, metric in zip(axes, metric_names):
        pivot = combined.pivot(index="Model", columns="Phase", values=metric)
        pivot.plot(kind="bar", ax=ax, color=["#2563EB", "#DC2626"],
                   edgecolor="white", width=0.7)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis='x', rotation=45)
        ax.legend(fontsize=8)

    fig.tight_layout()
    filepath = os.path.join(PLOTS_DIR, "10_smote_comparison.png")
    fig.savefig(filepath, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    📊 Saved: {filepath}")


def explain_metrics_importance() -> None:
    """
    Print explanation of why Recall and Precision are critical for fraud detection.
    """
    print("\n" + "=" * 70)
    print("  WHY RECALL & PRECISION MATTER IN FRAUD DETECTION")
    print("=" * 70)

    print("""
  In fraud detection, different metrics serve different business needs:

  📌 ACCURACY (% correct predictions):
     ⚠️  Misleading for imbalanced data! With 1.3% fraud, a model that predicts
     "not fraud" for everything achieves 98.7% accuracy but catches ZERO fraud.

  📌 PRECISION (of flagged transactions, how many are actually fraud):
     💡 High precision = fewer false alarms = less customer friction
     Banks waste resources investigating false positives.

  📌 RECALL (of all fraud, how much did we catch):
     🔴 THE MOST CRITICAL METRIC FOR FRAUD DETECTION
     Missing fraud (false negatives) = direct financial loss + reputation damage.
     A recall of 0.80 means 20% of fraud transactions go undetected.

  📌 F1 SCORE (harmonic mean of Precision & Recall):
     Balances both metrics. Ideal for comparing models overall.

  📌 ROC-AUC (area under the ROC curve):
     Measures the model's ability to distinguish fraud from legitimate across
     all probability thresholds. Higher = better discrimination.

  🎯 BUSINESS PRIORITY:
     Recall > F1 > Precision > ROC-AUC > Accuracy
     It's better to investigate 100 false alarms than miss 1 real fraud.
""")


def run_evaluation_pipeline(pipeline_results: dict) -> dict:
    """
    Execute the complete evaluation pipeline.

    Parameters
    ----------
    pipeline_results : dict
        Output from run_modeling_pipeline().

    Returns
    -------
    dict
        {"baseline_metrics": df, "smote_metrics": df}
    """
    print("\n" + "📈" * 35)
    print("  MODEL EVALUATION PIPELINE")
    print("📈" * 35)

    y_test = pipeline_results["y_test"]

    # Evaluate baseline models
    baseline_metrics = evaluate_all_models(
        y_test, pipeline_results["baseline_results"], "Baseline"
    )
    plot_confusion_matrices(y_test, pipeline_results["baseline_results"], "Baseline")
    plot_roc_curves(y_test, pipeline_results["baseline_results"], "Baseline")

    # Evaluate SMOTE models
    smote_metrics = evaluate_all_models(
        y_test, pipeline_results["smote_results"], "SMOTE"
    )
    plot_confusion_matrices(y_test, pipeline_results["smote_results"], "SMOTE")
    plot_roc_curves(y_test, pipeline_results["smote_results"], "SMOTE")

    # Compare before vs after
    plot_metrics_comparison(baseline_metrics, smote_metrics)

    # Explain metric importance
    explain_metrics_importance()

    print("\n" + "=" * 70)
    print("  ✅ EVALUATION COMPLETE — All plots saved to plots/ directory")
    print("=" * 70)

    return {
        "baseline_metrics": baseline_metrics,
        "smote_metrics": smote_metrics
    }


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("  Run this module through main.py for the full pipeline.")
