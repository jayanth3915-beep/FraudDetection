# =============================================================================
# column_mapper.py -- Automatic Column Detection & Mapping
# =============================================================================
# Detects and maps columns from any financial transactions CSV to the
# standard schema expected by the pipeline. Supports:
#   - Auto-detection based on common column name patterns
#   - Interactive user mapping for ambiguous columns
#   - Graceful handling of missing optional columns
# =============================================================================

import pandas as pd
import re

# ── Standard schema expected by the pipeline ────────────────────────────────
REQUIRED_COLUMNS = {
    "amount": {
        "description": "Transaction amount (numeric)",
        "patterns": [
            r"^amount$", r"^amt$", r"^transaction.?amount$", r"^txn.?amt$",
            r"^value$", r"^sum$", r"^total$", r"^price$"
        ],
        "dtype": "numeric"
    },
    "is_fraud": {
        "description": "Fraud label / target variable (0 or 1)",
        "patterns": [
            r"^is.?fraud$", r"^fraud$", r"^label$", r"^target$",
            r"^class$", r"^is.?fraudulent$", r"^fraudulent$",
            r"^isFraud$", r"^isFlaggedFraud$"
        ],
        "dtype": "binary"
    }
}

OPTIONAL_COLUMNS = {
    "timestamp": {
        "description": "Transaction date/time",
        "patterns": [
            r"^timestamp$", r"^date$", r"^time$", r"^datetime$",
            r"^trans.?date$", r"^transaction.?date$", r"^step$",
            r"^trans_date_trans_time$"
        ],
        "dtype": "datetime"
    },
    "transaction_type": {
        "description": "Transaction category/type",
        "patterns": [
            r"^transaction.?type$", r"^type$", r"^category$",
            r"^txn.?type$", r"^trans.?type$", r"^payment.?type$",
            r"^merchant.?category$"
        ],
        "dtype": "categorical"
    },
    "old_balance_origin": {
        "description": "Sender balance before transaction",
        "patterns": [
            r"^old.?balance.?orig", r"^oldbalanceOrg$", r"^balance.?before$",
            r"^sender.?balance$", r"^origin.?balance$"
        ],
        "dtype": "numeric"
    },
    "new_balance_origin": {
        "description": "Sender balance after transaction",
        "patterns": [
            r"^new.?balance.?orig", r"^newbalanceOrg$", r"^balance.?after$"
        ],
        "dtype": "numeric"
    },
    "old_balance_dest": {
        "description": "Receiver balance before transaction",
        "patterns": [
            r"^old.?balance.?dest", r"^oldbalanceDest$",
            r"^receiver.?balance$", r"^dest.?balance$"
        ],
        "dtype": "numeric"
    },
    "new_balance_dest": {
        "description": "Receiver balance after transaction",
        "patterns": [
            r"^new.?balance.?dest", r"^newbalanceDest$"
        ],
        "dtype": "numeric"
    },
    "customer_id": {
        "description": "Customer/sender identifier",
        "patterns": [
            r"^customer.?id$", r"^cust.?id$", r"^nameOrig$", r"^sender.?id$",
            r"^user.?id$", r"^account.?id$", r"^cc_num$"
        ],
        "dtype": "id"
    },
    "merchant_id": {
        "description": "Merchant/receiver identifier",
        "patterns": [
            r"^merchant.?id$", r"^merch.?id$", r"^nameDest$",
            r"^receiver.?id$", r"^merchant$"
        ],
        "dtype": "id"
    },
    "transaction_id": {
        "description": "Unique transaction identifier",
        "patterns": [
            r"^transaction.?id$", r"^txn.?id$", r"^trans.?id$",
            r"^id$", r"^index$"
        ],
        "dtype": "id"
    },
    "is_flagged": {
        "description": "System-flagged suspicious transaction",
        "patterns": [
            r"^is.?flagged", r"^flagged$", r"^suspicious$",
            r"^isFlaggedFraud$", r"^flag$"
        ],
        "dtype": "binary"
    }
}


def _match_column(col_name: str, patterns: list) -> bool:
    """Check if a column name matches any of the given regex patterns."""
    for pattern in patterns:
        if re.match(pattern, col_name, re.IGNORECASE):
            return True
    return False


def auto_detect_columns(df: pd.DataFrame) -> dict:
    """
    Automatically detect and map dataset columns to the standard schema.

    Parameters
    ----------
    df : pd.DataFrame
        The loaded dataset.

    Returns
    -------
    dict
        Mapping of standard_name -> actual_column_name.
        Example: {"amount": "txn_amount", "is_fraud": "fraud_label"}
    """
    print("\n" + "=" * 70)
    print("  AUTOMATIC COLUMN DETECTION")
    print("=" * 70)

    column_map = {}
    all_schemas = {**REQUIRED_COLUMNS, **OPTIONAL_COLUMNS}

    for standard_name, info in all_schemas.items():
        matched = None
        for col in df.columns:
            if _match_column(col, info["patterns"]):
                matched = col
                break

        # Also check for exact match (case-insensitive)
        if matched is None:
            for col in df.columns:
                if col.lower() == standard_name.lower():
                    matched = col
                    break

        if matched:
            column_map[standard_name] = matched
            is_req = "REQUIRED" if standard_name in REQUIRED_COLUMNS else "optional"
            print(f"  [OK]  {standard_name:25s} -> '{matched}' ({is_req})")
        elif standard_name in REQUIRED_COLUMNS:
            print(f"  [!!]  {standard_name:25s} -> NOT FOUND (REQUIRED)")
        else:
            print(f"  [--]  {standard_name:25s} -> not found (optional, will skip)")

    # Report unmapped columns from the dataset
    mapped_cols = set(column_map.values())
    unmapped = [c for c in df.columns if c not in mapped_cols]
    if unmapped:
        print(f"\n  Unmapped columns in dataset (will be kept as-is):")
        for col in unmapped:
            print(f"    - {col} ({df[col].dtype})")

    print("=" * 70)
    return column_map


def apply_column_mapping(df: pd.DataFrame, column_map: dict) -> pd.DataFrame:
    """
    Rename dataset columns to the standard schema names.

    Parameters
    ----------
    df : pd.DataFrame
        Original dataset.
    column_map : dict
        Mapping from standard_name -> actual_column_name.

    Returns
    -------
    pd.DataFrame
        Dataset with standardized column names.
    """
    # Build reverse mapping: actual_name -> standard_name
    rename_map = {actual: standard for standard, actual in column_map.items()}

    df = df.rename(columns=rename_map)

    print(f"\n  [OK] Renamed {len(rename_map)} columns to standard schema.")
    return df


def validate_required_columns(df: pd.DataFrame) -> bool:
    """
    Validate that all required columns are present after mapping.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with mapped columns.

    Returns
    -------
    bool
        True if all required columns are present.
    """
    missing = []
    for req_col in REQUIRED_COLUMNS:
        if req_col not in df.columns:
            missing.append(req_col)

    if missing:
        print(f"\n  [ERROR] Missing required columns: {missing}")
        print(f"  The dataset must contain at minimum:")
        for col, info in REQUIRED_COLUMNS.items():
            print(f"    - {col}: {info['description']}")
        return False

    # Validate target variable is binary
    target = df["is_fraud"]
    unique_vals = target.dropna().unique()
    if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        print(f"\n  [WARNING] Target 'is_fraud' has values: {unique_vals}")
        print(f"  Converting: values > 0 will be treated as fraud (1).")
        df["is_fraud"] = (df["is_fraud"] > 0).astype(int)

    print(f"  [OK] All required columns present and validated.")
    return True


def detect_and_map(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: detect columns, apply mapping, validate.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Dataset with standardized column names.

    Raises
    ------
    ValueError
        If required columns are missing.
    """
    column_map = auto_detect_columns(df)
    df = apply_column_mapping(df, column_map)

    if not validate_required_columns(df):
        raise ValueError(
            "Required columns missing. Please ensure your dataset has at "
            "minimum an 'amount' column and a fraud label column (0/1)."
        )

    return df
