# =============================================================================
# config.py — Project Configuration & Constants
# =============================================================================
# Centralizes all paths, constants, and hyperparameters for reproducibility.
# =============================================================================

import os

# ── Project Root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Directory Paths ───────────────────────────────────────────────────────────
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")

# ── Data File ─────────────────────────────────────────────────────────────────
DATASET_PATH = os.path.join(DATA_DIR, "synthetic_transactions.csv")

def update_dataset_path(new_path: str):
    global DATASET_PATH
    DATASET_PATH = new_path

# ── Random Seed (for reproducibility) ────────────────────────────────────────
RANDOM_SEED = 42

# ── Dataset Generation Parameters ────────────────────────────────────────────
NUM_TRANSACTIONS = 200_000          # Total transactions to generate
FRAUD_RATE = 0.013                  # ~1.3% fraud rate (realistic)
NUM_CUSTOMERS = 10_000
NUM_MERCHANTS = 5_000
SIMULATION_DAYS = 30                # 30-day transaction window

# ── Transaction Types ────────────────────────────────────────────────────────
TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

# ── Feature Lists ────────────────────────────────────────────────────────────
TARGET_COLUMN = "is_fraud"

NUMERIC_FEATURES = [
    "amount", "old_balance_origin", "new_balance_origin",
    "old_balance_dest", "new_balance_dest"
]

CATEGORICAL_FEATURES = ["transaction_type"]

ID_COLUMNS = ["transaction_id", "customer_id", "merchant_id"]

# ── Model Hyperparameters ────────────────────────────────────────────────────
TEST_SIZE = 0.20
SMOTE_SAMPLING_STRATEGY = 0.5       # Upsample minority to 50% of majority

# ── Anomaly Detection ────────────────────────────────────────────────────────
ISOLATION_FOREST_CONTAMINATION = 0.013
LOF_CONTAMINATION = 0.013

# ── Alert Thresholds (Real-Time Simulator) ───────────────────────────────────
ALERT_THRESHOLDS = {
    "LOW": 0.3,
    "MEDIUM": 0.5,
    "HIGH": 0.7,
    "CRITICAL": 0.9
}

# ── Plot Settings ────────────────────────────────────────────────────────────
PLOT_DPI = 150
PLOT_STYLE = "seaborn-v0_8-darkgrid"
FIGURE_SIZE = (12, 6)
HEATMAP_SIZE = (14, 10)

# ── Ensure directories exist ─────────────────────────────────────────────────
for directory in [DATA_DIR, PLOTS_DIR, REPORTS_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)

print(f"[CONFIG] Project root : {PROJECT_ROOT}")
print(f"[CONFIG] Data dir     : {DATA_DIR}")
print(f"[CONFIG] Plots dir    : {PLOTS_DIR}")
