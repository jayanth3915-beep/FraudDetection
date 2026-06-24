# =============================================================================
# realtime_simulator.py — Real-Time Fraud Detection Simulation
# =============================================================================
# Simulates real-time fraud detection by:
#   1. Accepting a single transaction record as input
#   2. Preprocessing and feature engineering on-the-fly
#   3. Running the trained model to get fraud probability
#   4. Generating color-coded alert messages based on risk level
#
# Alert Levels:
#   🟢 LOW      (probability < 30%)  — Normal transaction
#   🟡 MEDIUM   (30% - 50%)         — Monitor closely
#   🟠 HIGH     (50% - 70%)         — Manual review required
#   🔴 CRITICAL (> 70%)             — Block & investigate immediately
# =============================================================================

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    ALERT_THRESHOLDS, MODELS_DIR, RANDOM_SEED
)


class FraudDetector:
    """
    Real-time fraud detection engine.

    Loads a pre-trained model and provides transaction-level predictions
    with risk scoring and alert generation.
    """

    def __init__(self, model_path: str = None, model=None, feature_names: list = None):
        """
        Initialize the fraud detector.

        Parameters
        ----------
        model_path : str, optional
            Path to a saved model (.joblib file).
        model : object, optional
            Pre-loaded model object.
        feature_names : list
            List of feature names the model expects.
        """
        if model is not None:
            self.model = model
        elif model_path:
            self.model = joblib.load(model_path)
        else:
            # Try to load the best model from saved_models/
            default_path = os.path.join(MODELS_DIR, "random_forest.joblib")
            if os.path.exists(default_path):
                self.model = joblib.load(default_path)
            else:
                raise ValueError("No model provided or found. Train a model first.")

        self.feature_names = feature_names
        self.thresholds = ALERT_THRESHOLDS

    def _engineer_features(self, record: dict) -> dict:
        """
        Apply feature engineering to a single transaction record.

        Parameters
        ----------
        record : dict
            Raw transaction data.

        Returns
        -------
        dict
            Engineered features.
        """
        features = record.copy()

        # Amount features
        features["amount_log"] = np.log1p(features.get("amount", 0))

        # Balance change features
        old_bal = features.get("old_balance_origin", 0)
        new_bal = features.get("new_balance_origin", 0)
        features["balance_change_orig"] = abs(old_bal - new_bal)

        old_dest = features.get("old_balance_dest", 0)
        new_dest = features.get("new_balance_dest", 0)
        features["balance_change_dest"] = abs(new_dest - old_dest)

        # Balance error features
        amount = features.get("amount", 0)
        features["balance_error_orig"] = abs((old_bal - new_bal) - amount)
        features["balance_error_dest"] = abs((new_dest - old_dest) - amount)

        # Amount ratio
        features["amount_ratio"] = (
            amount / old_bal if old_bal > 0 else 0
        )
        features["amount_ratio"] = min(features["amount_ratio"], 10)

        # Temporal features
        hour = features.get("hour_of_day", 12)
        features["hour_of_day"] = hour
        features["is_night"] = 1 if hour >= 23 or hour <= 4 else 0
        features["day_of_week"] = features.get("day_of_week", 2)
        features["is_weekend"] = 1 if features["day_of_week"] >= 5 else 0

        # Account drain indicator
        features["balance_orig_zero"] = 1 if new_bal == 0 else 0

        # Amount-balance difference
        features["amount_balance_diff"] = abs(amount - features["balance_change_orig"])

        # Transaction type one-hot encoding
        txn_type = features.get("transaction_type", "PAYMENT")
        for t in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
            features[f"transaction_type_{t}"] = 1 if txn_type == t else 0

        return features

    def predict_transaction(self, record: dict) -> dict:
        """
        Predict whether a single transaction is fraudulent.

        Parameters
        ----------
        record : dict
            Transaction data with keys like 'amount', 'old_balance_origin', etc.

        Returns
        -------
        dict
            {
                "prediction": 0 or 1,
                "probability": float (0-1),
                "risk_level": str,
                "alert_message": str,
                "details": dict
            }
        """
        # Engineer features
        features = self._engineer_features(record)

        # Build feature vector in correct order
        if self.feature_names:
            feature_vector = [features.get(f, 0) for f in self.feature_names]
        else:
            # Use common feature set
            default_features = [
                "amount", "old_balance_origin", "new_balance_origin",
                "old_balance_dest", "new_balance_dest",
                "amount_log", "balance_change_orig", "balance_change_dest",
                "balance_error_orig", "balance_error_dest", "amount_ratio",
                "hour_of_day", "is_night", "balance_orig_zero",
                "amount_balance_diff"
            ]
            feature_vector = [features.get(f, 0) for f in default_features]
            self.feature_names = default_features

        X = np.array([feature_vector])

        # Predict
        prediction = self.model.predict(X)[0]
        probability = (
            self.model.predict_proba(X)[0][1]
            if hasattr(self.model, "predict_proba") else float(prediction)
        )

        # Determine risk level
        risk_level = self._get_risk_level(probability)

        # Generate alert message
        alert_msg = self._generate_alert(record, prediction, probability, risk_level)

        return {
            "prediction": int(prediction),
            "probability": round(float(probability), 4),
            "risk_level": risk_level,
            "alert_message": alert_msg,
            "details": {
                "amount": record.get("amount", 0),
                "transaction_type": record.get("transaction_type", "UNKNOWN"),
                "features_used": len(feature_vector)
            }
        }

    def _get_risk_level(self, probability: float) -> str:
        """Determine risk level based on fraud probability."""
        if probability >= self.thresholds["CRITICAL"]:
            return "CRITICAL"
        elif probability >= self.thresholds["HIGH"]:
            return "HIGH"
        elif probability >= self.thresholds["MEDIUM"]:
            return "MEDIUM"
        else:
            return "LOW"

    def _generate_alert(
        self, record: dict, prediction: int,
        probability: float, risk_level: str
    ) -> str:
        """Generate a formatted alert message."""
        icons = {
            "LOW": "🟢",
            "MEDIUM": "🟡",
            "HIGH": "🟠",
            "CRITICAL": "🔴"
        }
        actions = {
            "LOW": "No action required. Transaction appears normal.",
            "MEDIUM": "Monitor transaction. Slightly elevated risk detected.",
            "HIGH": "MANUAL REVIEW REQUIRED. High fraud probability detected.",
            "CRITICAL": "⚠️  BLOCK TRANSACTION! Extremely high fraud probability. Investigate immediately."
        }

        icon = icons.get(risk_level, "⚪")
        action = actions.get(risk_level, "Unknown risk level.")

        amount = record.get("amount", 0)
        txn_type = record.get("transaction_type", "UNKNOWN")

        alert = f"""
{'='*60}
  {icon} FRAUD DETECTION ALERT — {risk_level}
{'='*60}
  Transaction Type : {txn_type}
  Amount           : ${amount:,.2f}
  Fraud Prediction : {"🚨 FRAUDULENT" if prediction == 1 else "✅ LEGITIMATE"}
  Fraud Probability: {probability*100:.2f}%
  Risk Level       : {risk_level}
{'—'*60}
  Action: {action}
{'='*60}
"""
        return alert


def simulate_realtime_detection(model, feature_names: list, n_samples: int = 5) -> None:
    """
    Simulate real-time fraud detection with sample transactions.

    Parameters
    ----------
    model : trained classifier
        The ML model to use.
    feature_names : list
        Feature names the model expects.
    n_samples : int
        Number of sample transactions to simulate.
    """
    print("\n" + "🚨" * 35)
    print("  REAL-TIME FRAUD DETECTION SIMULATION")
    print("🚨" * 35)

    detector = FraudDetector(model=model, feature_names=feature_names)

    # Sample transactions (mix of legitimate and suspicious)
    sample_transactions = [
        {
            "amount": 125.50,
            "transaction_type": "PAYMENT",
            "old_balance_origin": 15000.00,
            "new_balance_origin": 14874.50,
            "old_balance_dest": 5000.00,
            "new_balance_dest": 5125.50,
            "hour_of_day": 14,
            "day_of_week": 2
        },
        {
            "amount": 250000.00,
            "transaction_type": "TRANSFER",
            "old_balance_origin": 250500.00,
            "new_balance_origin": 0.00,
            "old_balance_dest": 10000.00,
            "new_balance_dest": 260000.00,
            "hour_of_day": 2,
            "day_of_week": 6
        },
        {
            "amount": 50.00,
            "transaction_type": "DEBIT",
            "old_balance_origin": 5000.00,
            "new_balance_origin": 4950.00,
            "old_balance_dest": 100000.00,
            "new_balance_dest": 100050.00,
            "hour_of_day": 10,
            "day_of_week": 1
        },
        {
            "amount": 180000.00,
            "transaction_type": "CASH_OUT",
            "old_balance_origin": 180200.00,
            "new_balance_origin": 0.00,
            "old_balance_dest": 500.00,
            "new_balance_dest": 180500.00,
            "hour_of_day": 3,
            "day_of_week": 0
        },
        {
            "amount": 2500.00,
            "transaction_type": "PAYMENT",
            "old_balance_origin": 45000.00,
            "new_balance_origin": 42500.00,
            "old_balance_dest": 200000.00,
            "new_balance_dest": 202500.00,
            "hour_of_day": 16,
            "day_of_week": 3
        }
    ]

    for i, txn in enumerate(sample_transactions[:n_samples], 1):
        print(f"\n  ── Transaction #{i} ──")
        result = detector.predict_transaction(txn)
        print(result["alert_message"])

    print("\n  ✅ Real-time simulation complete!")
    print("=" * 70)


# ── Main Execution ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("  Run this module through main.py for the full pipeline.")
    print("  Or use the FraudDetector class directly:")
    print("    detector = FraudDetector(model_path='saved_models/random_forest.joblib')")
    print("    result = detector.predict_transaction({...})")
