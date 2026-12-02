# Internal SOP-AML-02: Enhanced Due Diligence (EDD) & Source of Funds

## 1. Triggers for Customer EDD Outreach
Enhanced Due Diligence (EDD) must be initiated before clearing funds or closing an alert when:
- A single transaction exceeds **1.5x** the account's historical average monthly volume (`amount_to_monthly_ratio > 1.5`) or exceeds a **3.0 standard deviation** spike (`amount_zscore_account > 3.0`).
- A Retail or SME account initiates cross-border wire transfers to a monitored corridor (`KY`, `AE`, `VG`, `HK`) without prior international history.
- Two or more near-threshold transactions ($8,800–$9,999) occur within a rolling **7-day window**.

## 2. Required Documentary Evidence
Analysts must request and verify at least two independent documents:
- Commercial contracts, signed invoices, or bills of lading justifying the transfer amount and counterparty.
- Audited financial statements, tax filings, or bank statements proving legitimate **Source of Funds (SoF)** and **Source of Wealth (SoW)**.
- Beneficial ownership registry extracts (UBO) when the counterparty is an offshore corporate entity.