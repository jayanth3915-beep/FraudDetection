# =============================================================================
# generate_dataset.py — Synthetic Financial Transaction Dataset Generator
# =============================================================================
# Generates ~200,000 realistic financial transactions with injected fraud
# patterns modeled after the PaySim simulation methodology.
#
# Fraud Patterns Injected:
#   1. Large TRANSFER / CASH_OUT amounts that drain origin balance to zero
#   2. Balance mismatch anomalies (amount ≠ balance delta)
#   3. Temporal clustering: frauds spike during late-night / early-morning hours
#   4. Specific transaction types are more susceptible (TRANSFER, CASH_OUT)
# =============================================================================

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from src.config import (
    RANDOM_SEED, NUM_TRANSACTIONS, FRAUD_RATE,
    NUM_CUSTOMERS, NUM_MERCHANTS, SIMULATION_DAYS,
    TRANSACTION_TYPES, DATASET_PATH, DATA_DIR
)
import os


def generate_synthetic_dataset(
    n_transactions: int = NUM_TRANSACTIONS,
    fraud_rate: float = FRAUD_RATE,
    seed: int = RANDOM_SEED,
    save: bool = True
) -> pd.DataFrame:
    """
    Generate a realistic synthetic financial transactions dataset.

    Parameters
    ----------
    n_transactions : int
        Total number of transactions to generate.
    fraud_rate : float
        Proportion of fraudulent transactions (0 to 1).
    seed : int
        Random seed for reproducibility.
    save : bool
        If True, saves the dataset to CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame with synthetic transaction data.
    """
    print("=" * 70)
    print("  SYNTHETIC DATASET GENERATOR")
    print("=" * 70)

    np.random.seed(seed)

    n_fraud = int(n_transactions * fraud_rate)
    n_legit = n_transactions - n_fraud

    print(f"  Generating {n_transactions:,} transactions...")
    print(f"  Legitimate : {n_legit:,} ({100*(1-fraud_rate):.1f}%)")
    print(f"  Fraudulent : {n_fraud:,} ({100*fraud_rate:.1f}%)")
    print("-" * 70)

    # ── 1. Transaction IDs ───────────────────────────────────────────────
    transaction_ids = [f"TXN_{i:07d}" for i in range(n_transactions)]

    # ── 2. Timestamps (spread over SIMULATION_DAYS) ──────────────────────
    base_date = datetime(2024, 1, 1)
    timestamps = [
        base_date + timedelta(
            days=np.random.randint(0, SIMULATION_DAYS),
            hours=np.random.randint(0, 24),
            minutes=np.random.randint(0, 60),
            seconds=np.random.randint(0, 60)
        )
        for _ in range(n_transactions)
    ]

    # ── 3. Customer & Merchant IDs ───────────────────────────────────────
    customer_ids = [
        f"CUST_{np.random.randint(1, NUM_CUSTOMERS+1):05d}"
        for _ in range(n_transactions)
    ]
    merchant_ids = [
        f"MERCH_{np.random.randint(1, NUM_MERCHANTS+1):05d}"
        for _ in range(n_transactions)
    ]

    # ── 4. Transaction Types ─────────────────────────────────────────────
    # Weighted: PAYMENT most common, CASH_IN least common
    type_weights = [0.35, 0.20, 0.20, 0.15, 0.10]
    transaction_types = np.random.choice(
        TRANSACTION_TYPES, size=n_transactions, p=type_weights
    )

    # ── 5. Amounts (log-normal distribution for realistic skew) ──────────
    amounts = np.round(np.random.lognormal(mean=7.5, sigma=1.8, size=n_transactions), 2)
    amounts = np.clip(amounts, 1.0, 500_000.0)  # Clip extreme values

    # ── 6. Balances ──────────────────────────────────────────────────────
    old_balance_origin = np.round(np.random.lognormal(mean=9, sigma=2, size=n_transactions), 2)
    old_balance_origin = np.clip(old_balance_origin, 0, 5_000_000)

    # For legitimate transactions, new_balance ≈ old_balance - amount (with noise)
    new_balance_origin = np.round(
        np.maximum(0, old_balance_origin - amounts + np.random.normal(0, 10, n_transactions)),
        2
    )

    old_balance_dest = np.round(np.random.lognormal(mean=8.5, sigma=2, size=n_transactions), 2)
    old_balance_dest = np.clip(old_balance_dest, 0, 5_000_000)

    new_balance_dest = np.round(
        old_balance_dest + amounts + np.random.normal(0, 10, n_transactions),
        2
    )
    new_balance_dest = np.maximum(0, new_balance_dest)

    # ── 7. Fraud Label ───────────────────────────────────────────────────
    is_fraud = np.zeros(n_transactions, dtype=int)

    # Select fraud indices (preferably TRANSFER and CASH_OUT)
    fraud_eligible = np.where(
        np.isin(transaction_types, ["TRANSFER", "CASH_OUT"])
    )[0]

    # If not enough eligible, supplement from other types
    if len(fraud_eligible) >= n_fraud:
        fraud_indices = np.random.choice(fraud_eligible, size=n_fraud, replace=False)
    else:
        extra_needed = n_fraud - len(fraud_eligible)
        non_eligible = np.setdiff1d(np.arange(n_transactions), fraud_eligible)
        extra_indices = np.random.choice(non_eligible, size=extra_needed, replace=False)
        fraud_indices = np.concatenate([fraud_eligible, extra_indices])

    is_fraud[fraud_indices] = 1

    # ── 8. Inject Fraud Patterns ─────────────────────────────────────────
    print("  Injecting fraud patterns...")

    for idx in fraud_indices:
        # Pattern 1: High amounts (fraudulent transactions tend to be larger)
        amounts[idx] = np.round(np.random.uniform(10_000, 350_000), 2)

        # Pattern 2: Drain origin balance to near zero
        old_balance_origin[idx] = amounts[idx] + np.random.uniform(0, 500)
        new_balance_origin[idx] = np.round(np.random.uniform(0, 50), 2)

        # Pattern 3: Destination balance anomaly
        new_balance_dest[idx] = np.round(
            old_balance_dest[idx] + amounts[idx] * np.random.uniform(0.8, 1.0), 2
        )

        # Pattern 4: Late-night timestamps (fraud clusters between 11 PM - 4 AM)
        fraud_hour = np.random.choice([23, 0, 1, 2, 3, 4])
        original_ts = timestamps[idx]
        timestamps[idx] = original_ts.replace(hour=fraud_hour)

    # ── 9. System Flagged (heuristic: flags large transactions) ──────────
    is_flagged = np.zeros(n_transactions, dtype=int)
    # Flag transactions > $200,000 (catches some fraud, many false positives)
    high_amount_mask = amounts > 200_000
    is_flagged[high_amount_mask] = 1
    # Also randomly flag ~0.5% of transactions (system noise)
    random_flags = np.random.choice(
        n_transactions, size=int(n_transactions * 0.005), replace=False
    )
    is_flagged[random_flags] = 1

    # ── 10. Assemble DataFrame ───────────────────────────────────────────
    df = pd.DataFrame({
        "transaction_id": transaction_ids,
        "timestamp": timestamps,
        "customer_id": customer_ids,
        "merchant_id": merchant_ids,
        "amount": amounts,
        "transaction_type": transaction_types,
        "old_balance_origin": old_balance_origin,
        "new_balance_origin": new_balance_origin,
        "old_balance_dest": old_balance_dest,
        "new_balance_dest": new_balance_dest,
        "is_flagged": is_flagged,
        "is_fraud": is_fraud
    })

    # Sort by timestamp
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── 11. Save to CSV ──────────────────────────────────────────────────
    if save:
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(DATASET_PATH, index=False)
        print(f"  ✓ Dataset saved to: {DATASET_PATH}")

    # ── 12. Summary Statistics ───────────────────────────────────────────
    print(f"\n  Dataset Shape        : {df.shape}")
    print(f"  Fraud Transactions   : {df['is_fraud'].sum():,}")
    print(f"  Fraud Rate           : {df['is_fraud'].mean()*100:.2f}%")
    print(f"  Flagged Transactions : {df['is_flagged'].sum():,}")
    print(f"  Amount Range         : ${df['amount'].min():,.2f} — ${df['amount'].max():,.2f}")
    print(f"  Date Range           : {df['timestamp'].min()} — {df['timestamp'].max()}")
    print("=" * 70)

    return df


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_synthetic_dataset()
    print("\nSample records:")
    print(df.head(10).to_string())
