import joblib
import numpy as np
import pandas as pd

from src.ml_engine.features import FEATURE_COLUMNS, build_features

TIER_LABELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}


class AMLTransactionScorer:
    def __init__(self, model_dir: str = "data/processed") -> None:
        self.scaler = joblib.load(f"{model_dir}/scaler.joblib")
        self.iso_forest = joblib.load(f"{model_dir}/iso_forest.joblib")
        self.rf_clf = joblib.load(f"{model_dir}/risk_classifier.joblib")

    def score_transaction(
        self,
        tx_id: str,
        transactions_df: pd.DataFrame,
        accounts_df: pd.DataFrame,
    ) -> dict:
        featured_df = build_features(transactions_df, accounts_df)
        for col in FEATURE_COLUMNS:
            if col not in featured_df.columns:
                featured_df[col] = 0

        row = featured_df[featured_df["tx_id"] == tx_id]
        if row.empty:
            raise ValueError(f"Transaction ID '{tx_id}' not found in dataset.")

        X_row = row[FEATURE_COLUMNS].fillna(0.0)
        X_scaled = self.scaler.transform(X_row)

        # 1. IsolationForest anomaly score & binary flag
        anomaly_score = float(self.iso_forest.decision_function(X_scaled)[0])
        is_anomaly = bool(self.iso_forest.predict(X_scaled)[0] == -1)

        # 2. RandomForest predicted tier & probabilities
        pred_tier = int(self.rf_clf.predict(X_row)[0])
        probs = self.rf_clf.predict_proba(X_row)[0]
        tier_probs = {
            TIER_LABELS[cls]: round(float(prob), 4)
            for cls, prob in zip(self.rf_clf.classes_, probs)
        }

        # 3. Extract human-readable behavioral risk drivers
        r = row.iloc[0]
        drivers = []
        if r["is_near_threshold"] == 1 or r["near_threshold_7d"] >= 2:
            drivers.append(
                f"Structuring signal: amount=${r['amount']:,.2f}, near-threshold count (7d)={int(r['near_threshold_7d'])}"
            )
        if r["is_high_risk_corridor"] == 1 or r["high_risk_7d"] >= 1:
            drivers.append(
                f"High-risk corridor exposure: dest={r['dest_country']}, high-risk tx (7d)={int(r['high_risk_7d'])}"
            )
        if r["amount_zscore_account"] > 2.5 or r["amount_to_monthly_ratio"] > 1.5:
            drivers.append(
                f"Value spike: z-score={r['amount_zscore_account']:.2f}, monthly ratio={r['amount_to_monthly_ratio']:.2f}x"
            )
        if r["tx_count_24h"] >= 4:
            drivers.append(f"High 24h velocity: {int(r['tx_count_24h'])} transactions in 24h")
        if is_anomaly and not drivers:
            drivers.append(f"Multivariate outlier detected (IsolationForest score={anomaly_score:.4f})")

        return {
            "tx_id": tx_id,
            "account_id": str(r["account_id"]),
            "amount": float(r["amount"]),
            "dest_country": str(r["dest_country"]),
            "channel": str(transactions_df.loc[transactions_df["tx_id"] == tx_id, "channel"].iloc[0]),
            "predicted_risk_tier": TIER_LABELS[pred_tier],
            "tier_probabilities": tier_probs,
            "anomaly_score": round(anomaly_score, 4),
            "is_anomaly": is_anomaly,
            "risk_drivers": drivers or ["Within normal behavioral baseline"],
        }


if __name__ == "__main__":
    tx_df = pd.read_csv("data/raw/transactions.csv")
    acc_df = pd.read_csv("data/raw/accounts.csv")
    sample_tx = tx_df[tx_df["is_suspicious"] == 1]["tx_id"].iloc[0]

    scorer = AMLTransactionScorer()
    result = scorer.score_transaction(sample_tx, tx_df, acc_df)
    print("Sample Scored Transaction:")
    for k, v in result.items():
        print(f"  {k}: {v}")