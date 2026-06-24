# =============================================================================
# data_cleaning.py — Data Quality & Preprocessing
# =============================================================================
# Performs comprehensive data cleaning:
#   1. Missing value detection and handling
#   2. Duplicate removal
#   3. Outlier detection and treatment (IQR method)
#   4. Data consistency validation
# =============================================================================

import pandas as pd
import numpy as np
from src.config import NUMERIC_FEATURES, TARGET_COLUMN


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check for missing values and handle them appropriately.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with missing values handled.
    """
    print("\n" + "=" * 70)
    print("  STEP 1: MISSING VALUE ANALYSIS")
    print("=" * 70)

    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100

    missing_report = pd.DataFrame({
        "Column": missing.index,
        "Missing Count": missing.values,
        "Missing %": missing_pct.values.round(2)
    })

    has_missing = missing_report[missing_report["Missing Count"] > 0]

    if len(has_missing) == 0:
        print("  ✓ No missing values found in the dataset!")
    else:
        print("  ⚠️  Missing values detected:")
        print(has_missing.to_string(index=False))

        # Handle missing values
        # Strategy: Fill numeric with median, categorical with mode
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in ["float64", "int64"]:
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"    → Filled '{col}' with median: {median_val:.2f}")
                else:
                    mode_val = df[col].mode()[0]
                    df[col].fillna(mode_val, inplace=True)
                    print(f"    → Filled '{col}' with mode: {mode_val}")

    print(f"\n  Total missing after handling: {df.isnull().sum().sum()}")
    print("=" * 70)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and remove duplicate records based on transaction_id.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with duplicates removed.
    """
    print("\n" + "=" * 70)
    print("  STEP 2: DUPLICATE DETECTION & REMOVAL")
    print("=" * 70)

    # Check for exact duplicates
    exact_dupes = df.duplicated().sum()
    print(f"  Exact duplicate rows     : {exact_dupes:,}")

    # Check for duplicate transaction IDs
    if "transaction_id" in df.columns:
        id_dupes = df.duplicated(subset=["transaction_id"]).sum()
        print(f"  Duplicate transaction IDs: {id_dupes:,}")

        if id_dupes > 0:
            df = df.drop_duplicates(subset=["transaction_id"], keep="first")
            print(f"  ✓ Removed {id_dupes:,} duplicate transaction IDs.")

    if exact_dupes > 0 and "transaction_id" not in df.columns:
        df = df.drop_duplicates(keep="first")
        print(f"  ✓ Removed {exact_dupes:,} exact duplicates.")

    if exact_dupes == 0 and id_dupes == 0:
        print("  ✓ No duplicates found!")

    print(f"  Dataset shape after dedup: {df.shape}")
    print("=" * 70)
    return df.reset_index(drop=True)


def detect_and_treat_outliers(
    df: pd.DataFrame,
    columns: list = None,
    method: str = "iqr",
    cap: bool = True
) -> pd.DataFrame:
    """
    Detect outliers using the IQR method and optionally cap them.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    columns : list, optional
        Columns to check. Defaults to NUMERIC_FEATURES.
    method : str
        Outlier detection method ('iqr').
    cap : bool
        If True, cap outliers at IQR bounds instead of removing.

    Returns
    -------
    pd.DataFrame
        Dataset with outliers treated.
    """
    print("\n" + "=" * 70)
    print("  STEP 3: OUTLIER DETECTION & TREATMENT")
    print("=" * 70)

    if columns is None:
        columns = [c for c in NUMERIC_FEATURES if c in df.columns]

    outlier_summary = []

    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Count outliers
        outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        pct = (outliers / len(df)) * 100

        outlier_summary.append({
            "Column": col,
            "Q1": round(Q1, 2),
            "Q3": round(Q3, 2),
            "IQR": round(IQR, 2),
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2),
            "Outliers": outliers,
            "Outlier %": round(pct, 2)
        })

        # Cap outliers (Winsorization)
        if cap and outliers > 0:
            df[col] = df[col].clip(lower=max(0, lower_bound), upper=upper_bound)

    summary_df = pd.DataFrame(outlier_summary)
    print(summary_df.to_string(index=False))

    if cap:
        print("\n  ✓ Outliers capped (Winsorized) at IQR bounds.")
        print("  Note: Lower bounds floored at 0 (amounts/balances can't be negative).")
    else:
        print("\n  ℹ️  Outliers detected but not treated (cap=False).")

    print("=" * 70)
    return df


def validate_data_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate logical consistency of the dataset.

    Checks:
    - Transaction amounts should be positive
    - Balances should be non-negative
    - new_balance_origin ≈ old_balance_origin - amount (for debits)
    - transaction_type values are valid

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.

    Returns
    -------
    pd.DataFrame
        Validated dataset.
    """
    print("\n" + "=" * 70)
    print("  STEP 4: DATA CONSISTENCY VALIDATION")
    print("=" * 70)

    issues = []

    # Check 1: Negative amounts
    neg_amounts = (df["amount"] < 0).sum()
    status = "✓" if neg_amounts == 0 else "⚠️"
    print(f"  {status} Negative amounts        : {neg_amounts:,}")
    if neg_amounts > 0:
        df.loc[df["amount"] < 0, "amount"] = df.loc[df["amount"] < 0, "amount"].abs()
        issues.append(f"Fixed {neg_amounts} negative amounts")

    # Check 2: Negative balances
    for col in ["old_balance_origin", "new_balance_origin",
                 "old_balance_dest", "new_balance_dest"]:
        if col in df.columns:
            neg_bal = (df[col] < 0).sum()
            status = "✓" if neg_bal == 0 else "⚠️"
            print(f"  {status} Negative {col}: {neg_bal:,}")
            if neg_bal > 0:
                df.loc[df[col] < 0, col] = 0
                issues.append(f"Fixed {neg_bal} negative values in {col}")

    # Check 3: Valid transaction types
    if "transaction_type" in df.columns:
        from src.config import TRANSACTION_TYPES
        invalid_types = ~df["transaction_type"].isin(TRANSACTION_TYPES)
        n_invalid = invalid_types.sum()
        status = "✓" if n_invalid == 0 else "⚠️"
        print(f"  {status} Invalid transaction types: {n_invalid:,}")

    # Check 4: Balance delta reasonableness (soft check)
    if "old_balance_origin" in df.columns and "new_balance_origin" in df.columns:
        df["_balance_error"] = abs(
            (df["old_balance_origin"] - df["new_balance_origin"]) - df["amount"]
        )
        large_errors = (df["_balance_error"] > df["amount"] * 0.5).sum()
        pct = (large_errors / len(df)) * 100
        print(f"  ℹ️  Balance delta errors > 50% : {large_errors:,} ({pct:.2f}%)")
        print(f"     (Expected for fraudulent transactions with manipulated balances)")
        df.drop(columns=["_balance_error"], inplace=True)

    # Check 5: Target variable values
    valid_targets = df[TARGET_COLUMN].isin([0, 1]).all()
    status = "✓" if valid_targets else "⚠️"
    print(f"  {status} Target variable (0/1 only): {valid_targets}")

    if len(issues) > 0:
        print(f"\n  Fixes applied: {len(issues)}")
        for fix in issues:
            print(f"    → {fix}")
    else:
        print(f"\n  ✓ All consistency checks passed!")

    print("=" * 70)
    return df


def run_full_cleaning_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the complete data cleaning pipeline in sequence.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset.
    """
    print("\n" + "🔧" * 35)
    print("  DATA CLEANING PIPELINE")
    print("🔧" * 35)

    df = check_missing_values(df)
    df = remove_duplicates(df)
    df = detect_and_treat_outliers(df)
    df = validate_data_consistency(df)

    print("\n" + "=" * 70)
    print("  ✅ DATA CLEANING COMPLETE")
    print(f"  Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("=" * 70)

    return df


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_loader import load_data
    df = load_data()
    df_clean = run_full_cleaning_pipeline(df)
