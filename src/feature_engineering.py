# =============================================================================
# feature_engineering.py — Feature Creation, Encoding & Selection
# =============================================================================
# Creates fraud-indicative features, encodes categoricals, scales numerics,
# and performs feature selection using mutual information scores.
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from src.config import (
    TARGET_COLUMN, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    ID_COLUMNS, RANDOM_SEED
)


def create_fraud_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer new features that capture fraud-related patterns.

    New Features Created:
    ---------------------
    - amount_log          : Log-transformed amount (reduces skew)
    - balance_change_orig : Absolute change in origin balance
    - balance_change_dest : Absolute change in destination balance
    - balance_error_orig  : Difference between expected and actual origin balance
    - balance_error_dest  : Difference between expected and actual dest balance
    - amount_ratio        : Amount as a fraction of origin balance
    - hour_of_day         : Hour extracted from timestamp
    - is_night            : 1 if transaction between 11 PM and 5 AM
    - day_of_week         : Day of the week (0=Mon, 6=Sun)
    - is_weekend          : 1 if Saturday or Sunday
    - balance_orig_zero   : 1 if new origin balance is zero (drained account)
    - amount_balance_diff : Difference between amount and balance change

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with new features appended.
    """
    print("\n" + "=" * 70)
    print("  STEP 1: FEATURE CREATION")
    print("=" * 70)

    df = df.copy()

    # ── Amount Features ──────────────────────────────────────────────────
    df["amount_log"] = np.log1p(df["amount"])
    print("  ✓ amount_log         — Log-transformed transaction amount")

    # ── Origin Balance Features ──────────────────────────────────────────
    if "old_balance_origin" in df.columns and "new_balance_origin" in df.columns:
        df["balance_change_orig"] = abs(df["old_balance_origin"] - df["new_balance_origin"])
        df["balance_error_orig"] = abs((df["old_balance_origin"] - df["new_balance_origin"]) - df["amount"])
        df["amount_ratio"] = np.where(df["old_balance_origin"] > 0, df["amount"] / df["old_balance_origin"], 0)
        df["amount_ratio"] = df["amount_ratio"].clip(0, 10)  # Cap extreme ratios
        df["balance_orig_zero"] = (df["new_balance_origin"] == 0).astype(int)
        df["amount_balance_diff"] = abs(df["amount"] - df["balance_change_orig"])
        print("  ✓ balance_change_orig — Absolute change in origin balance")
        print("  ✓ balance_error_orig — Mismatch between amount and balance delta")
        print("  ✓ amount_ratio       — Amount / Origin Balance (account drain indicator)")
        print("  ✓ balance_orig_zero  — Drained account indicator")
        print("  ✓ amount_balance_diff — |Amount - Balance Change|")
    else:
        print("  [SKIP] Origin Balance Features (columns missing)")

    # ── Destination Balance Features ─────────────────────────────────────
    if "old_balance_dest" in df.columns and "new_balance_dest" in df.columns:
        df["balance_change_dest"] = abs(df["new_balance_dest"] - df["old_balance_dest"])
        df["balance_error_dest"] = abs((df["new_balance_dest"] - df["old_balance_dest"]) - df["amount"])
        print("  ✓ balance_change_dest — Absolute change in dest balance")
        print("  ✓ balance_error_dest — Mismatch at destination")
    else:
        print("  [SKIP] Destination Balance Features (columns missing)")

    # ── Temporal Features ────────────────────────────────────────────────
    if "timestamp" in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            df["hour_of_day"] = df["timestamp"].dt.hour
            df["is_night"] = df["hour_of_day"].apply(lambda h: 1 if h >= 23 or h <= 4 else 0)
            df["day_of_week"] = df["timestamp"].dt.dayofweek
            df["is_weekend"] = df["day_of_week"].apply(lambda d: 1 if d >= 5 else 0)
            print("  ✓ hour_of_day        — Hour extracted from timestamp")
            print("  ✓ is_night           — Late night flag (11 PM – 5 AM)")
            print("  ✓ day_of_week        — Day of week (0=Mon)")
            print("  ✓ is_weekend         — Weekend flag")
        else:
            print("  [SKIP] Temporal Features ('timestamp' is not a valid datetime format)")

    print(f"\n  Total features after creation: {df.shape[1]}")
    print("=" * 70)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode categorical variables.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with categorical features.

    Returns
    -------
    pd.DataFrame
        Dataset with categoricals replaced by one-hot encoded columns.
    """
    print("\n" + "=" * 70)
    print("  STEP 2: CATEGORICAL ENCODING")
    print("=" * 70)

    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False, dtype=int)
            df = pd.concat([df, dummies], axis=1)
            df.drop(columns=[col], inplace=True)
            print(f"  ✓ One-hot encoded '{col}' → {list(dummies.columns)}")

    print(f"  Total columns after encoding: {df.shape[1]}")
    print("=" * 70)
    return df


def scale_numerical_features(df: pd.DataFrame, exclude: list = None) -> tuple:
    """
    Standardize numerical features using StandardScaler.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with numerical features.
    exclude : list, optional
        Columns to exclude from scaling.

    Returns
    -------
    tuple
        (scaled DataFrame, fitted StandardScaler)
    """
    print("\n" + "=" * 70)
    print("  STEP 3: FEATURE SCALING (StandardScaler)")
    print("=" * 70)

    if exclude is None:
        exclude = [TARGET_COLUMN, "is_flagged", "is_night", "is_weekend",
                   "balance_orig_zero"] + [c for c in df.columns if c.startswith("transaction_type_")]

    # Identify columns to scale
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_to_scale = [c for c in numeric_cols if c not in exclude and c in df.columns]

    scaler = StandardScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    print(f"  ✓ Scaled {len(cols_to_scale)} numerical features:")
    for col in cols_to_scale:
        print(f"    — {col}")
    print(f"  Mean → 0, Std → 1 applied.")
    print("=" * 70)

    return df, scaler


def select_features(df: pd.DataFrame, top_n: int = 15) -> tuple:
    """
    Perform feature selection using Mutual Information scores.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataset.
    top_n : int
        Number of top features to select.

    Returns
    -------
    tuple
        (selected feature names list, mutual info scores DataFrame)
    """
    print("\n" + "=" * 70)
    print("  STEP 4: FEATURE SELECTION (Mutual Information)")
    print("=" * 70)

    # Prepare feature matrix
    drop_cols = [TARGET_COLUMN] + [c for c in ID_COLUMNS if c in df.columns]
    if "timestamp" in df.columns:
        drop_cols.append("timestamp")

    feature_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    # Calculate mutual information scores
    mi_scores = mutual_info_classif(X, y, random_state=RANDOM_SEED, n_neighbors=5)

    mi_df = pd.DataFrame({
        "Feature": feature_cols,
        "MI_Score": mi_scores
    }).sort_values("MI_Score", ascending=False).reset_index(drop=True)

    print("\n  Feature Importance Ranking (Mutual Information):")
    print("  " + "-" * 45)
    for i, row in mi_df.head(top_n).iterrows():
        bar = "█" * int(row["MI_Score"] * 50)
        print(f"  {i+1:2d}. {row['Feature']:30s} {row['MI_Score']:.4f}  {bar}")

    selected_features = mi_df.head(top_n)["Feature"].tolist()

    print(f"\n  ✓ Selected top {top_n} features for modeling.")
    print(f"  Features: {selected_features}")

    # Explain importance
    print("\n  WHY THESE FEATURES MATTER:")
    explanations = {
        "amount": "Transaction size is the primary fraud indicator",
        "amount_log": "Log-transformed amount captures relative scale",
        "balance_change_orig": "Large balance drains suggest unauthorized transfers",
        "balance_error_orig": "Balance mismatches indicate manipulated records",
        "amount_ratio": "High ratio = transaction nearly empties the account",
        "balance_orig_zero": "Drained accounts are a hallmark of fraud",
        "is_night": "Night transactions have higher fraud probability",
        "hour_of_day": "Fraud clusters in specific hours",
        "old_balance_origin": "Initial balance context for the transaction",
        "new_balance_origin": "Post-transaction balance (zero = suspicious)"
    }
    for feat in selected_features[:8]:
        expl = explanations.get(feat, "Contributes predictive signal for fraud")
        print(f"    → {feat}: {expl}")

    print("=" * 70)
    return selected_features, mi_df


def run_feature_engineering_pipeline(df: pd.DataFrame) -> tuple:
    """
    Execute the complete feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset.

    Returns
    -------
    tuple
        (processed DataFrame, selected features list, scaler, MI scores)
    """
    print("\n" + "⚙️" * 35)
    print("  FEATURE ENGINEERING PIPELINE")
    print("⚙️" * 35)

    df = create_fraud_features(df)
    df = encode_categoricals(df)
    df, scaler = scale_numerical_features(df)
    selected_features, mi_scores = select_features(df)

    print("\n" + "=" * 70)
    print("  ✅ FEATURE ENGINEERING COMPLETE")
    print(f"  Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Selected features: {len(selected_features)}")
    print("=" * 70)

    return df, selected_features, scaler, mi_scores


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_loader import load_data
    from src.data_cleaning import run_full_cleaning_pipeline

    df = load_data()
    df = run_full_cleaning_pipeline(df)
    df, features, scaler, mi = run_feature_engineering_pipeline(df)
