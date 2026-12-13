import os
import uuid
from typing import List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from src.rag.retrievers import retrieve_compliance_context

load_dotenv()


# 1. Structured Output Schema for the Compliance Auditor
class ComplianceAssessment(BaseModel):
    risk_classification: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        description="Overall AML risk level based on transaction indicators and retrieved policies."
    )
    triggered_typologies: List[str] = Field(
        description="Specific AML typologies triggered (e.g., Structuring/Smurfing, Rapid Movement, High-Risk Jurisdiction)."
    )
    policy_citations: List[str] = Field(
        description="Exact regulatory rules or internal SOP sections cited from the retrieved context."
    )
    sar_required: bool = Field(
        description="Whether a Suspicious Activity Report (SAR) filing is recommended."
    )
    rationale: str = Field(
        description="Concise, auditable explanation linking transaction anomalies to cited policies."
    )


# 2. LangGraph State Definition
class AMLWorkflowState(TypedDict):
    alert_id: str
    transaction_summary: str
    anomaly_score: float
    retrieved_regulatory: List[str]
    retrieved_sop: List[str]
    assessment: Optional[dict]
    human_decision: Optional[Literal["APPROVED", "REJECTED", "ESCALATED"]]
    reviewer_notes: Optional[str]
    status: str


# 3. Initialize Gemini API LLM
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
    temperature=0.0,  # Deterministic output for regulatory consistency
)
structured_auditor_llm = llm.with_structured_output(ComplianceAssessment)


# 4. Graph Nodes
def policy_retrieval_node(state: AMLWorkflowState) -> dict:
    """Fetches relevant regulatory rules (FAISS) and internal SOPs (ChromaDB)."""
    context = retrieve_compliance_context(state["transaction_summary"])
    return {
        "retrieved_regulatory": context["regulatory_docs"],
        "retrieved_sop": context["sop_docs"],
        "status": "POLICIES_RETRIEVED",
    }


def compliance_auditor_node(state: AMLWorkflowState) -> dict:
    """Evaluates the transaction against retrieved policies using Gemini."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Senior AML Compliance Auditor. Analyze the flagged transaction "
                "strictly against the provided Regulatory Policies and Internal SOPs. "
                "Cite specific rules from the context and do not invent regulations.",
            ),
            (
                "human",
                "Alert ID: {alert_id}\n"
                "Anomaly Score: {anomaly_score}\n"
                "Transaction Summary: {transaction_summary}\n\n"
                "--- REGULATORY POLICIES (FAISS) ---\n{regulatory_context}\n\n"
                "--- INTERNAL SOPs (ChromaDB) ---\n{sop_context}",
            ),
        ]
    )

    chain = prompt | structured_auditor_llm
    result: ComplianceAssessment = chain.invoke(
        {
            "alert_id": state["alert_id"],
            "anomaly_score": state["anomaly_score"],
            "transaction_summary": state["transaction_summary"],
            "regulatory_context": "\n\n".join(state["retrieved_regulatory"]),
            "sop_context": "\n\n".join(state["retrieved_sop"]),
        }
    )

    return {
        "assessment": result.model_dump(),
        "status": "PENDING_HUMAN_REVIEW",
    }


def human_signoff_node(state: AMLWorkflowState) -> dict:
    """Pauses execution for compliance officer sign-off before finalizing."""
    review_payload = {
        "alert_id": state["alert_id"],
        "assessment": state["assessment"],
        "instruction": "Approve, reject, or escalate this SAR recommendation.",
    }
    decision_data = interrupt(review_payload)

    decision = decision_data.get("decision", "APPROVED")
    notes = decision_data.get("notes", "")

    return {
        "human_decision": decision,
        "reviewer_notes": notes,
        "status": decision,
    }


# 5. Build and Compile the StateGraph
def build_aml_graph():
    builder = StateGraph(AMLWorkflowState)

    builder.add_node("retrieve_policies", policy_retrieval_node)
    builder.add_node("compliance_auditor", compliance_auditor_node)
    builder.add_node("human_signoff", human_signoff_node)

    builder.add_edge(START, "retrieve_policies")
    builder.add_edge("retrieve_policies", "compliance_auditor")
    builder.add_edge("compliance_auditor", "human_signoff")
    builder.add_edge("human_signoff", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


aml_graph = build_aml_graph()


# 6. Local Smoke Test
if __name__ == "__main__":
    thread_config = {"configurable": {"thread_id": f"aml-test-{uuid.uuid4().hex[:8]}"}}

    initial_state: AMLWorkflowState = {
        "alert_id": "ALT-2026-0091",
        "transaction_summary": (
            "Customer executed 4 cash deposits of $9,500 each across 3 branches within "
            "48 hours, followed by an immediate outbound wire of $37,500 to an offshore entity."
        ),
        "anomaly_score": 0.94,
        "retrieved_regulatory": [],
        "retrieved_sop": [],
        "assessment": None,
        "human_decision": None,
        "reviewer_notes": None,
        "status": "NEW",
    }

    print("Running AML compliance workflow with Gemini API...")
    for event in aml_graph.stream(initial_state, config=thread_config):
        for node_name, output in event.items():
            if node_name == "__interrupt__":
                print("\n[__interrupt__] -> Execution paused for human sign-off.")
                continue
            print(f"\n[{node_name}] -> status: {output.get('status')}")
            if "assessment" in output:
                print("Assessment:", output["assessment"])

    # Simulate human-in-the-loop approval (moved outside the stream loop so it resumes once)
    final_state = aml_graph.invoke(
        Command(resume={"decision": "APPROVED", "notes": "Verified structuring pattern; SAR approved."}),
        config=thread_config,
    )
    print("\nFinal status after resume:", final_state["status"])