import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.ml_engine.features import FEATURE_COLUMNS, build_features


def main() -> None:
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("docs/images", exist_ok=True)

    tx_df = pd.read_csv("data/raw/transactions.csv")
    acc_df = pd.read_csv("data/raw/accounts.csv")

    featured_df = build_features(tx_df, acc_df)

    # Ensure all expected feature columns exist even if a category is absent in a small sample
    for col in FEATURE_COLUMNS:
        if col not in featured_df.columns:
            featured_df[col] = 0

    X = featured_df[FEATURE_COLUMNS].fillna(0.0)
    y = featured_df["risk_tier"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features for anomaly detection
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 1. Unsupervised Anomaly Detection (IsolationForest)
    # Lower decision_function scores indicate stronger anomalies
    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.08,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_scaled)

    test_anomaly_scores = iso_forest.decision_function(X_test_scaled)
    test_iso_preds = np.where(iso_forest.predict(X_test_scaled) == -1, 1, 0)
    actual_high_risk = (y_test == 2).astype(int)

    print("=== IsolationForest vs. Actual HIGH Risk (Tier 2) ===")
    print(classification_report(actual_high_risk, test_iso_preds, target_names=["Normal/Med", "Anomaly/High"]))

    # 2. Supervised Risk Tier Classifier (RandomForestClassifier)
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_train)

    y_pred = rf_clf.predict(X_test)
    print("=== RandomForestClassifier Risk Tier Report ===")
    print(classification_report(y_test, y_pred, target_names=["LOW (0)", "MEDIUM (1)", "HIGH (2)"]))

    # 3. Diagnostic Matplotlib Chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Anomaly score distribution by true risk tier
    for tier, label in [(0, "LOW"), (1, "MEDIUM"), (2, "HIGH")]:
        mask = (y_test == tier).to_numpy()
        axes[0].hist(test_anomaly_scores[mask], bins=25, alpha=0.65, label=label)
    axes[0].set_title("IsolationForest Anomaly Scores by Risk Tier")
    axes[0].set_xlabel("Decision Function Score (lower = more anomalous)")
    axes[0].set_ylabel("Transaction Count")
    axes[0].legend()

    # Right: RandomForest confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("RandomForest Risk Tier Confusion Matrix")
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_xticklabels(["LOW", "MED", "HIGH"])
    axes[1].set_yticklabels(["LOW", "MED", "HIGH"])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            axes[1].text(c, r, str(cm[r, c]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("docs/images/ml_evaluation.png", dpi=150)
    plt.close(fig)

    # 4. Save artifacts & featured dataset
    featured_df.to_parquet("data/processed/featured_transactions.parquet", index=False)
    joblib.dump(scaler, "data/processed/scaler.joblib")
    joblib.dump(iso_forest, "data/processed/iso_forest.joblib")
    joblib.dump(rf_clf, "data/processed/risk_classifier.joblib")
    print("Saved models and evaluation plot to data/processed/ and docs/images/ml_evaluation.png")


if __name__ == "__main__":
    main()