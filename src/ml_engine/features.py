import numpy as np
import pandas as pd

HIGH_RISK_COUNTRIES = {"KY", "AE", "VG", "HK"}


def build_features(transactions_df: pd.DataFrame, accounts_df: pd.DataFrame) -> pd.DataFrame:
    df = transactions_df.copy()
    acc = accounts_df.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed")
    df = df.sort_values(["account_id", "timestamp", "tx_id"]).reset_index(drop=True)

    # Merge account metadata
    df = df.merge(
        acc[["account_id", "customer_tier", "home_country", "avg_monthly_volume", "account_age_days"]],
        on="account_id",
        how="left",
    )

    # Basic transaction & risk-corridor signals
    df["log_amount"] = np.log1p(df["amount"])
    df["is_high_risk_corridor"] = df["dest_country"].isin(HIGH_RISK_COUNTRIES).astype(int)
    df["is_cross_border"] = (df["dest_country"] != df["home_country"]).astype(int)
    df["is_near_threshold"] = ((df["amount"] >= 8800.0) & (df["amount"] < 10000.0)).astype(int)
    df["amount_to_monthly_ratio"] = df["amount"] / np.maximum(df["avg_monthly_volume"], 1.0)
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["is_off_hours"] = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 22)).astype(int)

    # Time-window rolling aggregations per account
    # Using a timestamp index enables time-offset rolling windows ("24h", "7d")
    indexed = df.set_index("timestamp")

    tx_count_24h = []
    amount_sum_7d = []
    near_threshold_7d = []
    high_risk_7d = []
    cum_mean_amount = []
    cum_std_amount = []

    for _, grp in indexed.groupby("account_id", sort=False):
        cnt_24h = grp["amount"].rolling("24h").count().to_numpy()
        sum_7d = grp["amount"].rolling("7d").sum().to_numpy()
        near_7d = grp["is_near_threshold"].rolling("7d").sum().to_numpy()
        hr_7d = grp["is_high_risk_corridor"].rolling("7d").sum().to_numpy()

        # Expanding prior history (shifted by 1 to avoid self-leakage on first/current tx)
        prior_amt = grp["amount"].shift(1)
        exp_mean = prior_amt.expanding(min_periods=1).mean().fillna(grp["amount"].iloc[0]).to_numpy()
        exp_std = prior_amt.expanding(min_periods=2).std().fillna(1.0).clip(lower=1.0).to_numpy()

        tx_count_24h.extend(cnt_24h)
        amount_sum_7d.extend(sum_7d)
        near_threshold_7d.extend(near_7d)
        high_risk_7d.extend(hr_7d)
        cum_mean_amount.extend(exp_mean)
        cum_std_amount.extend(exp_std)

    df["tx_count_24h"] = tx_count_24h
    df["amount_sum_7d"] = amount_sum_7d
    df["near_threshold_7d"] = near_threshold_7d
    df["high_risk_7d"] = high_risk_7d
    df["amount_zscore_account"] = (df["amount"] - np.array(cum_mean_amount)) / np.array(cum_std_amount)

    # One-hot encode low-cardinality categoricals
    df = pd.get_dummies(df, columns=["customer_tier", "channel"], drop_first=False, dtype=int)

    # Multi-class risk target for supervised training when label exists:
    # 0 = LOW, 1 = MEDIUM (near-threshold or cross-border/off-hours without full suspicious flag), 2 = HIGH
    if "is_suspicious" in df.columns:
        conditions = [
            df["is_suspicious"] == 1,
            (df["is_near_threshold"] == 1) | (df["is_high_risk_corridor"] == 1) | (df["amount_zscore_account"] > 2.5),
        ]
        df["risk_tier"] = np.select(conditions, [2, 1], default=0)

    return df


FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "amount_to_monthly_ratio",
    "amount_zscore_account",
    "tx_count_24h",
    "amount_sum_7d",
    "near_threshold_7d",
    "high_risk_7d",
    "is_high_risk_corridor",
    "is_cross_border",
    "is_near_threshold",
    "is_off_hours",
    "account_age_days",
    "customer_tier_RETAIL",
    "customer_tier_AFFLUENT",
    "customer_tier_SME",
    "channel_WIRE",
    "channel_ACH",
    "channel_ONLINE_TRANSFER",
]