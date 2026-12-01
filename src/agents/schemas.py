from typing import Annotated, Any, Literal, TypedDict
import operator
from pydantic import BaseModel, Field


class PolicyGapAudit(BaseModel):
    violated_rules: list[str] = Field(
        description="Specific regulatory statutes or internal SOP IDs triggered (e.g., 31 CFR 1020.320, SOP-AML-01)."
    )
    missing_edd_controls: list[str] = Field(
        description="Required Enhanced Due Diligence documents or checks currently missing before clearance."
    )
    escalation_required: bool = Field(
        description="True if the alert requires Tier-2 MLRO escalation and SAR drafting."
    )
    audit_rationale: str = Field(
        description="Concise compliance reasoning linking ML risk drivers to regulatory and SOP rules."
    )


class SARReportDraft(BaseModel):
    subject_account_id: str = Field(description="Primary account ID under investigation.")
    suspicious_activity_type: str = Field(
        description="Typology classification (e.g., Structuring, High-Risk Corridor Layering, Value Spike)."
    )
    five_ws_narrative: str = Field(
        description="Formal FinCEN-style SAR narrative covering Who, What, When, Where, and Why with exact figures."
    )
    recommended_action: Literal["FILE_SAR", "REQUEST_EDD_AND_HOLD", "CLOSE_WITH_MONITORING"] = Field(
        description="Recommended compliance disposition."
    )
    cited_sources: list[str] = Field(
        description="Exact policy filenames cited in the narrative."
    )


class AMLAgentState(TypedDict):
    tx_id: str
    scored_tx: dict[str, Any]
    search_query: str
    regulatory_context: list[dict[str, str]]
    sop_context: list[dict[str, str]]
    gap_audit: dict[str, Any]
    sar_draft: dict[str, Any]
    human_decision: str
    reviewer_notes: str
    audit_trail: Annotated[list[str], operator.add]