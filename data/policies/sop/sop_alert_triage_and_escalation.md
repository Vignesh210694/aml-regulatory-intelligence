# Internal SOP-AML-01: Alert Triage, Escalation & SAR SLA

## 1. Risk Tier Routing Matrix
- **LOW Risk Tier (Score < 0.35, No Anomaly Flag):** Auto-close with audit log retention unless linked to an active law enforcement subpoena.
- **MEDIUM Risk Tier (Single Rule Trigger or Moderate Z-Score 2.5–3.5):** Assign to Tier-1 Compliance Analyst for manual review within **5 business days**. Request supporting invoices if cross-border.
- **HIGH Risk Tier (Confirmed ML Anomaly, Structuring Pattern, or Multi-Trigger Alert):** Immediately escalate to Tier-2 Senior AML Investigator and MLRO queue within **24 hours**.

## 2. Mandatory SAR Drafting Standards
For any escalated HIGH risk alert where suspicious activity cannot be mitigated through customer documentation:
1. Prepare a preliminary SAR narrative detailing the **Five Ws** (Who, What, When, Where, Why).
2. Cite exact transaction IDs, dollar amounts, 7-day rolling velocity, and violated regulatory rules (e.g., 31 CFR 1020.320).
3. Submit final SAR to FinCEN within **30 calendar days** of initial alert detection (or **60 days** if no suspect was initially identified).