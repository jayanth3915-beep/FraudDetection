# =============================================================================
# data_loader.py — Dataset Loading & Initial Exploration
# =============================================================================
# Loads the financial transactions dataset and provides functions for
# initial data understanding: shape, types, samples, feature descriptions,
# and class balance analysis.
# =============================================================================

import pandas as pd
import numpy as np
from src.config import DATASET_PATH, TARGET_COLUMN


def load_data(filepath: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load the financial transactions dataset from CSV.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset with parsed datetime column.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist.
    """
    print("=" * 70)
    print("  LOADING DATASET")
    print("=" * 70)

    try:
        df = pd.read_csv(filepath, parse_dates=["timestamp"])
        print(f"  ✓ Dataset loaded from: {filepath}")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"  ✗ Dataset not found at: {filepath}\n"
            f"    Run generate_dataset.py first to create the dataset."
        )

    # ── Display Basic Information ────────────────────────────────────────
    print(f"\n  Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\n  Columns:\n    {list(df.columns)}")

    print("\n  Data Types:")
    print("  " + "-" * 40)
    for col, dtype in df.dtypes.items():
        print(f"    {col:<25s} {str(dtype)}")

    print("\n  First 5 Records:")
    print(df.head().to_string(index=False))

    print("\n  Statistical Summary (Numeric):")
    print(df.describe().round(2).to_string())

    print("=" * 70)
    return df


def describe_features(df: pd.DataFrame) -> None:
    """
    Print detailed descriptions of each feature and the target variable.

    Parameters
    ----------
    df : pd.DataFrame
        The loaded dataset.
    """
    print("\n" + "=" * 70)
    print("  FEATURE DESCRIPTIONS")
    print("=" * 70)

    descriptions = {
        "transaction_id":     "Unique identifier for each transaction (string).",
        "timestamp":          "Date and time when the transaction occurred.",
        "customer_id":        "Unique identifier of the customer initiating the transaction.",
        "merchant_id":        "Unique identifier of the receiving merchant/account.",
        "amount":             "Transaction amount in USD. Ranges from small payments to large transfers.",
        "transaction_type":   "Category of transaction: PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN.",
        "old_balance_origin": "Customer's account balance BEFORE the transaction.",
        "new_balance_origin": "Customer's account balance AFTER the transaction.",
        "old_balance_dest":   "Recipient's account balance BEFORE the transaction.",
        "new_balance_dest":   "Recipient's account balance AFTER the transaction.",
        "is_flagged":         "System-generated flag for suspicious transactions (1 = flagged).",
        "is_fraud":           "TARGET VARIABLE — 1 if the transaction is fraudulent, 0 otherwise."
    }

    for col in df.columns:
        desc = descriptions.get(col, "No description available.")
        print(f"\n  📌 {col}")
        print(f"     Type  : {df[col].dtype}")
        print(f"     Nulls : {df[col].isnull().sum()}")
        if df[col].dtype in ["int64", "float64"]:
            print(f"     Range : {df[col].min()} — {df[col].max()}")
        elif df[col].dtype == "object":
            print(f"     Unique: {df[col].nunique()}")
        print(f"     Desc  : {desc}")


def check_class_balance(df: pd.DataFrame) -> dict:
    """
    Analyze the balance of the target variable (is_fraud).

    Parameters
    ----------
    df : pd.DataFrame
        The loaded dataset.

    Returns
    -------
    dict
        Dictionary with class counts and percentages.
    """
    print("\n" + "=" * 70)
    print("  CLASS BALANCE ANALYSIS")
    print("=" * 70)

    counts = df[TARGET_COLUMN].value_counts()
    percentages = df[TARGET_COLUMN].value_counts(normalize=True) * 100

    labels = {0: "Non-Fraud (Legitimate)", 1: "Fraud"}

    balance_info = {}
    for cls in counts.index:
        label = labels.get(cls, f"Class {cls}")
        count = counts[cls]
        pct = percentages[cls]
        print(f"  {label:30s} : {count:>8,} ({pct:.2f}%)")
        balance_info[label] = {"count": count, "percentage": round(pct, 2)}

    # ── Imbalance Ratio ──────────────────────────────────────────────────
    ratio = counts[0] / counts[1] if counts[1] > 0 else float("inf")
    print(f"\n  Imbalance Ratio: {ratio:.1f} : 1 (Non-Fraud : Fraud)")

    if ratio > 10:
        print("  ⚠️  HIGHLY IMBALANCED — SMOTE or class weights required!")
    elif ratio > 3:
        print("  ⚡ Moderately imbalanced — consider balancing techniques.")
    else:
        print("  ✓  Reasonably balanced dataset.")

    print("=" * 70)
    return balance_info


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    describe_features(df)
    check_class_balance(df)
