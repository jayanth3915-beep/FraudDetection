# =============================================================================
# main.py -- End-to-End Fraud Detection Pipeline Runner
# =============================================================================
# Orchestrates the complete fraud detection pipeline from data loading
# through model evaluation, anomaly detection, and real-time simulation.
#
# Usage:
#   python main.py                              # Use synthetic dataset
#   python main.py --data path/to/your.csv      # Use your own CSV file
#   python main.py --data data.csv --target fraud_label  # Custom target column
#
# Pipeline Steps:
#   1. Load dataset (synthetic or user-provided CSV)
#   2. Auto-detect & map columns
#   3. Clean data
#   4. Exploratory Data Analysis
#   5. Feature Engineering
#   6. Train ML models (with SMOTE)
#   7. Evaluate models
#   8. Anomaly detection
#   9. Real-time fraud simulation
#   10. Print final summary
# =============================================================================

import sys
import os
import io
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

# Fix Windows console encoding for Unicode characters
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Fraud Detection -- End-to-End ML Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                # Use synthetic dataset (200K txns)
  python main.py --data transactions.csv        # Use your own CSV file
  python main.py --data data.csv --target Class  # Custom target column name
  python main.py --data data.csv --no-eda       # Skip EDA plots (faster)
        """
    )
    parser.add_argument(
        "--data", "-d",
        type=str,
        default=None,
        help="Path to your CSV dataset file. If not provided, generates synthetic data."
    )
    parser.add_argument(
        "--target", "-t",
        type=str,
        default=None,
        help="Name of the target/fraud column in your CSV (e.g., 'Class', 'fraud', 'label'). "
             "Auto-detected if not provided."
    )
    parser.add_argument(
        "--no-eda",
        action="store_true",
        help="Skip EDA visualization generation (faster execution)."
    )
    parser.add_argument(
        "--no-anomaly",
        action="store_true",
        help="Skip anomaly detection (faster execution)."
    )
    return parser.parse_args()


def main():
    """Execute the complete fraud detection pipeline."""

    args = parse_arguments()
    start_time = time.time()

    print("\n")
    print("+" + "=" * 68 + "+")
    print("|" + "  FRAUD DETECTION -- END-TO-END ML PIPELINE".center(68) + "|")
    print("|" + "  Financial Transaction Fraud Analysis".center(68) + "|")
    print("+" + "=" * 68 + "+")
    print()

    # =====================================================================
    # STEP 1: Dataset Loading
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 1/9: DATASET LOADING")
    print("-" * 70)

    import pandas as pd
    from src.config import DATASET_PATH, update_dataset_path

    if args.data:
        # ── User-provided CSV ────────────────────────────────────────────
        csv_path = os.path.abspath(args.data)
        if not os.path.exists(csv_path):
            print(f"  [ERROR] File not found: {csv_path}")
            sys.exit(1)

        print(f"  Loading user dataset: {csv_path}")
        update_dataset_path(csv_path)

        # Try to auto-detect date columns
        df = pd.read_csv(csv_path)
        for col in df.columns:
            if df[col].dtype == "object":
                try:
                    pd.to_datetime(df[col].head(10))
                    df[col] = pd.to_datetime(df[col], errors="coerce")
                    print(f"  [OK] Parsed '{col}' as datetime.")
                except (ValueError, TypeError):
                    pass

        print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        print(f"  Columns: {list(df.columns)}")

    else:
        # ── Synthetic dataset ────────────────────────────────────────────
        from src.generate_dataset import generate_synthetic_dataset

        if os.path.exists(DATASET_PATH):
            print(f"  [INFO] Synthetic dataset exists: {DATASET_PATH}")
            df = pd.read_csv(DATASET_PATH, parse_dates=["timestamp"])
        else:
            df = generate_synthetic_dataset()

        print(f"  Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # =====================================================================
    # STEP 2: Column Detection & Mapping
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 2/9: COLUMN DETECTION & MAPPING")
    print("-" * 70)

    from src.column_mapper import detect_and_map

    # If user specified a target column, rename it before auto-detection
    if args.target and args.target in df.columns:
        if args.target != "is_fraud":
            print(f"  [OK] Using '{args.target}' as target column.")
            df = df.rename(columns={args.target: "is_fraud"})

    df = detect_and_map(df)

    # Show class balance
    from src.data_loader import check_class_balance
    check_class_balance(df)

    # =====================================================================
    # STEP 3: Data Cleaning
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 3/9: DATA CLEANING")
    print("-" * 70)

    from src.data_cleaning import run_full_cleaning_pipeline
    df = run_full_cleaning_pipeline(df)

    # =====================================================================
    # STEP 4: Exploratory Data Analysis
    # =====================================================================
    if not args.no_eda:
        print("\n" + "-" * 70)
        print("  PHASE 4/9: EXPLORATORY DATA ANALYSIS")
        print("-" * 70)

        from src.eda import run_full_eda
        run_full_eda(df)
    else:
        print("\n  [SKIP] EDA skipped (--no-eda flag).")

    # =====================================================================
    # STEP 5: Feature Engineering
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 5/9: FEATURE ENGINEERING")
    print("-" * 70)

    from src.feature_engineering import run_feature_engineering_pipeline
    df, selected_features, scaler, mi_scores = run_feature_engineering_pipeline(df)

    # =====================================================================
    # STEP 6: Machine Learning Models
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 6/9: MACHINE LEARNING MODELS")
    print("-" * 70)

    from src.models import run_modeling_pipeline
    pipeline_results = run_modeling_pipeline(df, selected_features)

    # =====================================================================
    # STEP 7: Model Evaluation
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 7/9: MODEL EVALUATION")
    print("-" * 70)

    from src.evaluation import run_evaluation_pipeline
    eval_results = run_evaluation_pipeline(pipeline_results)

    # =====================================================================
    # STEP 8: Anomaly Detection
    # =====================================================================
    if not args.no_anomaly:
        print("\n" + "-" * 70)
        print("  PHASE 8/9: ANOMALY DETECTION")
        print("-" * 70)

        from src.anomaly_detection import run_anomaly_detection_pipeline

        X_test = pipeline_results["X_test"]
        y_test = pipeline_results["y_test"]

        anomaly_results = run_anomaly_detection_pipeline(
            X_test, y_test,
            supervised_metrics=eval_results["smote_metrics"]
        )
    else:
        print("\n  [SKIP] Anomaly detection skipped (--no-anomaly flag).")

    # =====================================================================
    # STEP 9: Real-Time Fraud Simulation
    # =====================================================================
    print("\n" + "-" * 70)
    print("  PHASE 9/9: REAL-TIME FRAUD SIMULATION")
    print("-" * 70)

    from src.realtime_simulator import simulate_realtime_detection

    # Use the best SMOTE model (Random Forest by default)
    best_model_name = "Random Forest"
    if best_model_name in pipeline_results["smote_results"]:
        best_model = pipeline_results["smote_results"][best_model_name]["model"]
    else:
        first_key = list(pipeline_results["smote_results"].keys())[0]
        best_model = pipeline_results["smote_results"][first_key]["model"]

    simulate_realtime_detection(best_model, selected_features)

    # =====================================================================
    # FINAL SUMMARY
    # =====================================================================
    elapsed = time.time() - start_time

    print("\n")
    print("+" + "=" * 68 + "+")
    print("|" + "  PIPELINE EXECUTION COMPLETE".center(68) + "|")
    print("+" + "=" * 68 + "+")

    from src.config import TARGET_COLUMN
    total_txn = len(df)
    fraud_txn = int(df[TARGET_COLUMN].sum())
    print(f"  Dataset          : {total_txn:,} transactions ({fraud_txn:,} fraud)")
    if args.data:
        print(f"  Source           : {args.data}")

    smote_metrics = eval_results["smote_metrics"]
    best_row = smote_metrics.loc[smote_metrics["F1 Score"].idxmax()]
    print(f"  Best Model       : {best_row['Model']}")
    print(f"  F1 Score         : {best_row['F1 Score']:.4f}")
    print(f"  Recall           : {best_row['Recall']:.4f}")
    print(f"  ROC-AUC          : {best_row['ROC-AUC']:.4f}")
    print(f"  Plots saved      : plots/ directory")
    print(f"  Models saved     : saved_models/ directory")
    print(f"  Time elapsed     : {elapsed:.1f} seconds")

    print("\n  Next steps:")
    print("    1. Run: python dashboard/app.py (interactive dashboard)")
    print("    2. Review reports/ directory for documentation")
    print("    3. Check plots/ directory for all visualizations")
    print("+" + "=" * 68 + "+")


if __name__ == "__main__":
    main()
