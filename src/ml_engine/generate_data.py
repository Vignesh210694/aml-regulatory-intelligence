import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()


def generate_accounts(n_accounts: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tiers = rng.choice(["RETAIL", "AFFLUENT", "SME"], size=n_accounts, p=[0.65, 0.20, 0.15])
    home_countries = rng.choice(["US", "GB", "DE", "SG", "IN"], size=n_accounts, p=[0.4, 0.15, 0.15, 0.15, 0.15])

    base_monthly = []
    for tier in tiers:
        if tier == "RETAIL":
            base_monthly.append(round(float(rng.uniform(1500, 8000)), 2))
        elif tier == "AFFLUENT":
            base_monthly.append(round(float(rng.uniform(8000, 35000)), 2))
        else:
            base_monthly.append(round(float(rng.uniform(15000, 90000)), 2))

    return pd.DataFrame({
        "account_id": [f"ACC-{1000 + i}" for i in range(n_accounts)],
        "customer_tier": tiers,
        "home_country": home_countries,
        "avg_monthly_volume": base_monthly,
        "account_age_days": rng.integers(30, 2500, size=n_accounts),
    })


def generate_transactions(
    accounts_df: pd.DataFrame,
    n_transactions: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    high_risk_countries = ["KY", "AE", "VG", "HK"]
    low_risk_countries = accounts_df["home_country"].unique().tolist()

    # ~8% of accounts exhibit suspicious AML behavior
    suspicious_accounts = set(
        rng.choice(accounts_df["account_id"].values, size=max(5, int(len(accounts_df) * 0.08)), replace=False)
    )

    account_lookup = accounts_df.set_index("account_id").to_dict(orient="index")
    start_dt = datetime(2026, 9, 1, 0, 0, 0)

    rows = []
    for i in range(n_transactions):
        acc_id = str(rng.choice(accounts_df["account_id"].values))
        acc_info = account_lookup[acc_id]
        is_sus_account = acc_id in suspicious_accounts

        # Decide if this specific transaction is a suspicious pattern
        inject_pattern = is_sus_account and (rng.random() < 0.55)
        pattern_type = "NORMAL"

        if inject_pattern:
            pattern_type = str(rng.choice(["STRUCTURING", "HIGH_VALUE_SPIKE", "HIGH_RISK_CORRIDOR"]))

        if pattern_type == "STRUCTURING":
            # Just below a $10,000 reporting threshold
            amount = round(float(rng.uniform(8800, 9900)), 2)
            dest_country = acc_info["home_country"]
            hours_offset = float(rng.uniform(0, 24 * 60))
            is_suspicious = 1
        elif pattern_type == "HIGH_VALUE_SPIKE":
            amount = round(float(acc_info["avg_monthly_volume"] * rng.uniform(1.8, 4.5)), 2)
            dest_country = str(rng.choice(low_risk_countries + high_risk_countries))
            hours_offset = float(rng.uniform(0, 24 * 60))
            is_suspicious = 1
        elif pattern_type == "HIGH_RISK_CORRIDOR":
            amount = round(float(rng.uniform(4500, 25000)), 2)
            dest_country = str(rng.choice(high_risk_countries))
            hours_offset = float(rng.uniform(0, 24 * 60))
            is_suspicious = 1
        else:
            typical_tx = max(50.0, acc_info["avg_monthly_volume"] / 12.0)
            amount = round(float(rng.lognormal(mean=np.log(typical_tx), sigma=0.55)), 2)
            dest_country = str(rng.choice(low_risk_countries, p=[0.75] + [0.25 / max(1, len(low_risk_countries) - 1)] * (len(low_risk_countries) - 1)))
            hours_offset = float(rng.uniform(0, 24 * 60))
            is_suspicious = 0

        tx_time = start_dt + timedelta(hours=hours_offset)
        rows.append({
            "tx_id": f"TX-{100000 + i}",
            "account_id": acc_id,
            "amount": amount,
            "currency": "USD",
            "timestamp": tx_time.isoformat(sep=" "),
            "counterparty_id": f"CP-{rng.integers(1, 600):04d}",
            "dest_country": dest_country,
            "channel": str(rng.choice(["WIRE", "ACH", "ONLINE_TRANSFER"], p=[0.35, 0.35, 0.30])),
            "pattern_type": pattern_type,
            "is_suspicious": is_suspicious,
        })

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return df


def main() -> None:
    os.makedirs("data/raw", exist_ok=True)
    accounts_df = generate_accounts(n_accounts=200, seed=42)
    tx_df = generate_transactions(accounts_df, n_transactions=5000, seed=42)

    accounts_df.to_csv("data/raw/accounts.csv", index=False)
    tx_df.to_csv("data/raw/transactions.csv", index=False)

    db_url = os.getenv("MYSQL_URL", "sqlite:///./data/raw/aml_dev.db")
    engine = create_engine(db_url)
    accounts_df.to_sql("accounts", engine, if_exists="replace", index=False)
    tx_df.to_sql("transactions", engine, if_exists="replace", index=False)

    print(f"Generated {len(accounts_df)} accounts and {len(tx_df)} transactions.")
    print("Suspicious breakdown:\n", tx_df["pattern_type"].value_counts())
    print(f"Saved CSVs to data/raw/ and loaded tables into {db_url}")


if __name__ == "__main__":
    main()