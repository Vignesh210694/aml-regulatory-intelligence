import json
import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.nodes import (
    human_approval_node,
    policy_gap_auditor_node,
    policy_retriever_node,
    sar_drafter_node,
    triage_node,
)
from src.agents.schemas import AMLAgentState
from src.ml_engine.scorer import AMLTransactionScorer


def route_after_audit(state: AMLAgentState) -> str:
    risk_tier = state["scored_tx"].get("predicted_risk_tier", "LOW")
    escalate = state["gap_audit"].get("escalation_required", False)
    if risk_tier == "HIGH" or escalate:
        return "sar_drafter_node"
    return END


def build_aml_graph():
    workflow = StateGraph(AMLAgentState)

    workflow.add_node("triage_node", triage_node)
    workflow.add_node("policy_retriever_node", policy_retriever_node)
    workflow.add_node("policy_gap_auditor_node", policy_gap_auditor_node)
    workflow.add_node("sar_drafter_node", sar_drafter_node)
    workflow.add_node("human_approval_node", human_approval_node)

    workflow.add_edge(START, "triage_node")
    workflow.add_edge("triage_node", "policy_retriever_node")
    workflow.add_edge("policy_retriever_node", "policy_gap_auditor_node")
    workflow.add_conditional_edges(
        "policy_gap_auditor_node",
        route_after_audit,
        {
            "sar_drafter_node": "sar_drafter_node",
            END: END,
        },
    )
    workflow.add_edge("sar_drafter_node", "human_approval_node")
    workflow.add_edge("human_approval_node", END)

    memory = MemorySaver()
    return workflow.compile(
        checkpointer=memory,
        interrupt_before=["human_approval_node"],
    )


if __name__ == "__main__":
    tx_df = pd.read_csv("data/raw/transactions.csv")
    acc_df = pd.read_csv("data/raw/accounts.csv")
    high_risk_tx_id = tx_df[tx_df["is_suspicious"] == 1]["tx_id"].iloc[0]

    scorer = AMLTransactionScorer()
    scored_payload = scorer.score_transaction(high_risk_tx_id, tx_df, acc_df)

    app = build_aml_graph()
    thread_config = {"configurable": {"thread_id": f"case_{high_risk_tx_id}"}}

    print(f"=== Running Multi-Agent AML Investigation for {high_risk_tx_id} ===")
    paused_state = app.invoke(
        {"tx_id": high_risk_tx_id, "scored_tx": scored_payload, "audit_trail": []},
        config=thread_config,
    )

    snapshot = app.get_state(thread_config)
    print(f"\nGraph paused before node(s): {snapshot.next}")
    print("\n--- Drafted SAR Report (Awaiting Human-in-the-Loop Sign-Off) ---")
    print(json.dumps(paused_state.get("sar_draft", {}), indent=2))

    # Simulate Compliance Officer resuming execution with approval
    print("\n=== Simulating MLRO Human Sign-Off ===")
    app.update_state(
        thread_config,
        {
            "human_decision": "APPROVED_FOR_FINCEN_FILING",
            "reviewer_notes": "Confirmed structuring + offshore corridor mismatch; cleared for FinCEN e-filing.",
        },
    )
    final_state = app.invoke(None, config=thread_config)

    print("\n--- Complete Audit Trail ---")
    for entry in final_state["audit_trail"]:
        print(" •", entry)