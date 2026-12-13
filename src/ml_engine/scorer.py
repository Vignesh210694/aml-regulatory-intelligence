from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.ml_engine.features import FEATURE_COLUMNS, build_features

TIER_LABELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}


class AMLTransactionScorer:
    def __init__(self, model_dir: str = "data/processed") -> None:
        base_path = Path(model_dir)
        self.scaler = joblib.load(base_path / "scaler.joblib")
        self.iso_forest = joblib.load(base_path / "iso_forest.joblib")
        self.rf_clf = joblib.load(base_path / "risk_classifier.joblib")

    def _resolve_channel(self, tx_id: str, transactions_df: pd.DataFrame, row: pd.Series) -> str:
        if "channel" in transactions_df.columns:
            matches = transactions_df.loc[transactions_df["tx_id"] == tx_id, "channel"]
            if not matches.empty and pd.notna(matches.iloc[0]):
                return str(matches.iloc[0])

        for col, label in [
            ("channel_WIRE", "WIRE"),
            ("channel_ACH", "ACH"),
            ("channel_ONLINE_TRANSFER", "ONLINE_TRANSFER"),
        ]:
            if col in row.index and float(row[col]) == 1.0:
                return label
        return "UNKNOWN"

    def score_transaction(
        self,
        tx_id_or_payload: str | dict[str, Any],
        transactions_df: pd.DataFrame,
        accounts_df: pd.DataFrame,
    ) -> dict[str, Any]:
        tx_df = transactions_df.copy()

        if isinstance(tx_id_or_payload, dict):
            tx_id = str(tx_id_or_payload.get("tx_id") or "TX-LIVE")
            existing = tx_df[tx_df["tx_id"] == tx_id]
            if existing.empty:
                new_row = {
                    "tx_id": tx_id,
                    "account_id": str(tx_id_or_payload["account_id"]),
                    "amount": float(tx_id_or_payload["amount"]),
                    "currency": str(tx_id_or_payload.get("currency", "USD")),
                    "timestamp": str(tx_id_or_payload.get("timestamp", "2026-12-03 10:00:00")),
                    "counterparty_id": str(tx_id_or_payload.get("counterparty_id", "CP-0001")),
                    "dest_country": str(tx_id_or_payload.get("dest_country", "US")),
                    "channel": str(tx_id_or_payload.get("channel", "WIRE")),
                }
                tx_df = pd.concat(
                    [tx_df.drop(columns=["pattern_type", "is_suspicious"], errors="ignore"), pd.DataFrame([new_row])],
                    ignore_index=True,
                )
        else:
            tx_id = str(tx_id_or_payload)

        featured_df = build_features(tx_df, accounts_df)
        for col in FEATURE_COLUMNS:
            if col not in featured_df.columns:
                featured_df[col] = 0

        matched = featured_df[featured_df["tx_id"] == tx_id]
        if matched.empty:
            raise ValueError(f"Transaction ID '{tx_id}' not found in dataset.")

        row_df = matched.iloc[-1:]
        r = row_df.iloc[0]

        X_row = row_df[FEATURE_COLUMNS].fillna(0.0)
        X_scaled = self.scaler.transform(X_row)

        # 1. IsolationForest anomaly score & binary flag
        anomaly_score = float(self.iso_forest.decision_function(X_scaled)[0])
        is_anomaly = bool(self.iso_forest.predict(X_scaled)[0] == -1)

        # 2. RandomForest predicted tier & probabilities
        pred_tier = int(self.rf_clf.predict(X_row)[0])
        probs = self.rf_clf.predict_proba(X_row)[0]
        tier_probs = {
            TIER_LABELS.get(int(cls), str(cls)): round(float(prob), 4)
            for cls, prob in zip(self.rf_clf.classes_, probs)
        }
        risk_tier = TIER_LABELS.get(pred_tier, "MEDIUM")

        # 3. Extract human-readable behavioral risk drivers
        drivers: list[str] = []
        amount = float(r.get("amount", 0.0))
        near_7d = int(float(r.get("near_threshold_7d", 0)))
        is_near = int(float(r.get("is_near_threshold", 0)))
        dest_country = str(r.get("dest_country", "UNKNOWN"))
        hr_7d = int(float(r.get("high_risk_7d", 0)))
        is_hr_corridor = int(float(r.get("is_high_risk_corridor", 0)))
        z_score = float(r.get("amount_zscore_account", 0.0))
        monthly_ratio = float(r.get("amount_to_monthly_ratio", 0.0))
        tx_24h = int(float(r.get("tx_count_24h", 0)))

        if is_near == 1 or near_7d >= 2:
            drivers.append(
                f"Structuring signal: amount=${amount:,.2f}, near-threshold count (7d)={near_7d}"
            )
        if is_hr_corridor == 1 or hr_7d >= 1:
            drivers.append(
                f"High-risk corridor exposure: dest={dest_country}, high-risk tx (7d)={hr_7d}"
            )
        if z_score > 2.5 or monthly_ratio > 1.5:
            drivers.append(
                f"Value spike: z-score={z_score:.2f}, monthly ratio={monthly_ratio:.2f}x"
            )
        if tx_24h >= 4:
            drivers.append(f"High 24h velocity: {tx_24h} transactions in 24h")
        if is_anomaly and not drivers:
            drivers.append(f"Multivariate outlier detected (IsolationForest score={anomaly_score:.4f})")

        final_drivers = drivers or ["Within normal behavioral baseline"]
        channel_val = self._resolve_channel(tx_id, tx_df, r)

        return {
            "tx_id": tx_id,
            "account_id": str(r.get("account_id", "")),
            "amount": amount,
            "dest_country": dest_country,
            "channel": channel_val,
            "risk_tier": risk_tier,
            "predicted_risk_tier": risk_tier,
            "tier_probabilities": tier_probs,
            "anomaly_score": round(anomaly_score, 4),
            "is_anomaly": is_anomaly,
            "top_drivers": final_drivers,
            "risk_drivers": final_drivers,
        }


if __name__ == "__main__":
    tx_df = pd.read_csv("data/raw/transactions.csv")
    acc_df = pd.read_csv("data/raw/accounts.csv")
    scorer = AMLTransactionScorer()

    # Test 1: Existing transaction ID
    suspicious_rows = tx_df[tx_df["is_suspicious"] == 1]
    sample_tx = suspicious_rows["tx_id"].iloc[0] if not suspicious_rows.empty else tx_df["tx_id"].iloc[0]
    print("Existing TX score:", scorer.score_transaction(sample_tx, tx_df, acc_df)["risk_tier"])

    # Test 2: New live transaction dict
    live_tx = {
        "tx_id": "TX-LIVE-9001",
        "account_id": "ACC-1005",
        "amount": 9450.0,
        "currency": "USD",
        "timestamp": "2026-12-03 02:15:00",
        "counterparty_id": "CP-0042",
        "dest_country": "KY",
        "channel": "WIRE",
    }
    print("Live TX score:", scorer.score_transaction(live_tx, tx_df, acc_df))