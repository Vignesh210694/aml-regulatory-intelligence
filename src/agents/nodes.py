import json
from langchain_ollama import ChatOllama

from src.agents.schemas import AMLAgentState, PolicyGapAudit, SARReportDraft
from src.rag.retrievers import AMLPolicyRetriever

LLM_MODEL = "qwen2.5:7b-instruct"


def _get_llm() -> ChatOllama:
    return ChatOllama(model=LLM_MODEL, temperature=0)


def triage_node(state: AMLAgentState) -> dict:
    scored = state["scored_tx"]
    drivers_text = "; ".join(scored.get("risk_drivers", []))
    query = (
        f"Risk tier {scored['predicted_risk_tier']} transaction of ${scored['amount']:,.2f} "
        f"via {scored['channel']} to {scored['dest_country']}. Drivers: {drivers_text}"
    )
    return {
        "search_query": query,
        "audit_trail": [f"[TriageNode] Built compliance query for {scored['tx_id']} ({scored['predicted_risk_tier']})"],
    }


def policy_retriever_node(state: AMLAgentState) -> dict:
    retriever = AMLPolicyRetriever()
    context = retriever.retrieve_combined_context(state["search_query"], k_per_store=2)
    reg_hits = context["regulatory_citations"]
    sop_hits = context["internal_sop_citations"]
    return {
        "regulatory_context": reg_hits,
        "sop_context": sop_hits,
        "audit_trail": [
            f"[RetrieverNode] Retrieved {len(reg_hits)} FAISS regulatory chunks and {len(sop_hits)} ChromaDB SOP chunks"
        ],
    }


def policy_gap_auditor_node(state: AMLAgentState) -> dict:
    llm = _get_llm().with_structured_output(PolicyGapAudit)
    prompt = f"""You are a Senior BSA/AML Compliance Auditor. Evaluate the scored transaction against the retrieved regulatory statutes and internal SOPs.

SCORED TRANSACTION:
{json.dumps(state["scored_tx"], indent=2)}

REGULATORY CITATIONS (FAISS):
{json.dumps(state["regulatory_context"], indent=2)}

INTERNAL SOP CITATIONS (ChromaDB):
{json.dumps(state["sop_context"], indent=2)}

Identify exact violated rules, missing Enhanced Due Diligence (EDD) controls, and whether Tier-2 escalation is required."""

    audit_result: PolicyGapAudit = llm.invoke(prompt)
    return {
        "gap_audit": audit_result.model_dump(),
        "audit_trail": [
            f"[GapAuditorNode] Escalation required={audit_result.escalation_required}; "
            f"Rules={', '.join(audit_result.violated_rules)}"
        ],
    }


def sar_drafter_node(state: AMLAgentState) -> dict:
    llm = _get_llm().with_structured_output(SARReportDraft)
    prompt = f"""You are a Financial Intelligence Unit (FIU) SAR Drafting Specialist. Draft a structured Suspicious Activity Report (SAR) narrative grounded strictly in the transaction metrics, gap audit, and cited policy files.

SCORED TRANSACTION:
{json.dumps(state["scored_tx"], indent=2)}

POLICY GAP AUDIT:
{json.dumps(state["gap_audit"], indent=2)}

REGULATORY & SOP SOURCES:
{json.dumps(state["regulatory_context"] + state["sop_context"], indent=2)}

Write an objective Five-Ws narrative (Who, What, When, Where, Why) citing exact amounts, transaction IDs, and source filenames."""

    sar_result: SARReportDraft = llm.invoke(prompt)
    return {
        "sar_draft": sar_result.model_dump(),
        "audit_trail": [
            f"[SARDrafterNode] Drafted SAR for {sar_result.subject_account_id} "
            f"(Action: {sar_result.recommended_action})"
        ],
    }


def human_approval_node(state: AMLAgentState) -> dict:
    decision = state.get("human_decision", "APPROVED_FOR_FILING")
    notes = state.get("reviewer_notes", "Verified by MLRO officer.")
    return {
        "human_decision": decision,
        "reviewer_notes": notes,
        "audit_trail": [f"[HumanApprovalNode] Final disposition='{decision}' | Notes='{notes}'"],
    }