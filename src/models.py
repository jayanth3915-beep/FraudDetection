# =============================================================================
# models.py — Machine Learning Model Training
# =============================================================================
# Trains and compares four classification models for fraud detection:
#   1. Logistic Regression
#   2. Decision Tree
#   3. Random Forest
#   4. XGBoost (Gradient Boosting)
#
# Also handles SMOTE-based class imbalance correction and compares
# model performance before and after balancing.
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    TARGET_COLUMN, TEST_SIZE, RANDOM_SEED,
    SMOTE_SAMPLING_STRATEGY, MODELS_DIR
)

# Try importing XGBoost and SMOTE
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("  ⚠️  XGBoost not installed. Skipping XGBoost model.")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("  ⚠️  imbalanced-learn not installed. SMOTE unavailable.")


def prepare_data(df: pd.DataFrame, selected_features: list) -> tuple:
    """
    Prepare train/test splits for modeling.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataset.
    selected_features : list
        List of feature column names to use.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    print("\n" + "=" * 70)
    print("  DATA PREPARATION FOR MODELING")
    print("=" * 70)

    # Ensure all selected features exist
    available = [f for f in selected_features if f in df.columns]
    missing = set(selected_features) - set(available)
    if missing:
        print(f"  ⚠️  Missing features (dropped): {missing}")

    X = df[available]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    print(f"  Training set : {X_train.shape[0]:,} samples ({y_train.sum():,} fraud)")
    print(f"  Test set     : {X_test.shape[0]:,} samples ({y_test.sum():,} fraud)")
    print(f"  Features     : {X_train.shape[1]}")
    print(f"  Train fraud% : {y_train.mean()*100:.2f}%")
    print(f"  Test fraud%  : {y_test.mean()*100:.2f}%")
    print("=" * 70)

    return X_train, X_test, y_train, y_test


def get_model_definitions() -> dict:
    """
    Define all models with their hyperparameters.

    Returns
    -------
    dict
        Dictionary of model name → model instance.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            solver="lbfgs",
            n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=75,   # ~1/fraud_rate to handle imbalance
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            use_label_encoder=False,
            n_jobs=-1,
            verbosity=0
        )

    return models


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    label: str = "Baseline"
) -> dict:
    """
    Train all models and return predictions.

    Parameters
    ----------
    X_train, y_train : Training data.
    X_test : Test features (for predictions).
    label : str
        Label for this training run (e.g., "Baseline", "SMOTE").

    Returns
    -------
    dict
        {model_name: {"model": fitted_model, "predictions": array, "probabilities": array}}
    """
    print(f"\n" + "=" * 70)
    print(f"  TRAINING MODELS — {label}")
    print("=" * 70)

    models = get_model_definitions()
    results = {}

    for name, model in models.items():
        print(f"\n  🔧 Training: {name}...")

        try:
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

            results[name] = {
                "model": model,
                "predictions": y_pred,
                "probabilities": y_prob
            }

            fraud_predicted = y_pred.sum()
            print(f"    ✓ Trained successfully. Predicted {fraud_predicted:,} fraud cases.")

        except Exception as e:
            print(f"    ✗ Error training {name}: {e}")

    print(f"\n  ✓ Trained {len(results)} models ({label})")
    print("=" * 70)
    return results


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series) -> tuple:
    """
    Apply SMOTE to balance the training set.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels.

    Returns
    -------
    tuple
        (X_resampled, y_resampled)
    """
    print("\n" + "=" * 70)
    print("  CLASS IMBALANCE HANDLING — SMOTE")
    print("=" * 70)

    print("\n  WHY CLASS IMBALANCE MATTERS:")
    print("  " + "-" * 50)
    print("  • Fraud is rare (~1-2% of transactions)")
    print("  • Models trained on imbalanced data tend to predict 'not fraud' for everything")
    print("  • This gives high accuracy (98%+) but MISSES actual fraud — which is the goal!")
    print("  • SMOTE creates synthetic fraud examples by interpolating between existing ones")
    print("  • This helps the model learn fraud patterns without simply duplicating records")

    print(f"\n  BEFORE SMOTE:")
    print(f"    Non-Fraud: {(y_train == 0).sum():,}")
    print(f"    Fraud    : {(y_train == 1).sum():,}")
    print(f"    Ratio    : {(y_train == 0).sum() / (y_train == 1).sum():.1f} : 1")

    if not SMOTE_AVAILABLE:
        print("\n  ⚠️  SMOTE not available (imbalanced-learn not installed).")
        print("  Using class weights instead (already set in model definitions).")
        return X_train, y_train

    smote = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        random_state=RANDOM_SEED,
        k_neighbors=5
    )

    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"\n  AFTER SMOTE:")
    print(f"    Non-Fraud: {(y_resampled == 0).sum():,}")
    print(f"    Fraud    : {(y_resampled == 1).sum():,}")
    print(f"    Ratio    : {(y_resampled == 0).sum() / (y_resampled == 1).sum():.1f} : 1")
    print(f"    Total    : {len(y_resampled):,} samples (was {len(y_train):,})")

    print("=" * 70)
    return X_resampled, y_resampled


def save_best_model(results: dict, model_name: str = None) -> str:
    """
    Save the best-performing model to disk.

    Parameters
    ----------
    results : dict
        Model results dictionary.
    model_name : str, optional
        Specific model to save. If None, saves all.

    Returns
    -------
    str
        Path to saved model.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    if model_name and model_name in results:
        path = os.path.join(MODELS_DIR, f"{model_name.lower().replace(' ', '_')}.joblib")
        joblib.dump(results[model_name]["model"], path)
        print(f"  ✓ Saved model: {path}")
        return path
    else:
        paths = []
        for name, data in results.items():
            path = os.path.join(MODELS_DIR, f"{name.lower().replace(' ', '_')}.joblib")
            joblib.dump(data["model"], path)
            paths.append(path)
            print(f"  ✓ Saved: {path}")
        return paths


def run_modeling_pipeline(df: pd.DataFrame, selected_features: list) -> dict:
    """
    Execute the complete modeling pipeline:
    1. Prepare data
    2. Train baseline models
    3. Apply SMOTE
    4. Train SMOTE models
    5. Save best model

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataset.
    selected_features : list
        Selected feature names.

    Returns
    -------
    dict
        {
            "X_train", "X_test", "y_train", "y_test",
            "baseline_results", "smote_results"
        }
    """
    print("\n" + "🤖" * 35)
    print("  MACHINE LEARNING PIPELINE")
    print("🤖" * 35)

    # Step 1: Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df, selected_features)

    # Step 2: Train baseline models (before SMOTE)
    baseline_results = train_models(X_train, y_train, X_test, label="Baseline (No SMOTE)")

    # Step 3: Apply SMOTE
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)

    # Step 4: Train SMOTE models
    smote_results = train_models(X_train_smote, y_train_smote, X_test, label="After SMOTE")

    # Step 5: Save models
    print("\n  Saving trained models...")
    save_best_model(smote_results)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "baseline_results": baseline_results,
        "smote_results": smote_results
    }


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_loader import load_data
    from src.data_cleaning import run_full_cleaning_pipeline
    from src.feature_engineering import run_feature_engineering_pipeline

    df = load_data()
    df = run_full_cleaning_pipeline(df)
    df, features, scaler, mi = run_feature_engineering_pipeline(df)
    pipeline = run_modeling_pipeline(df, features)
