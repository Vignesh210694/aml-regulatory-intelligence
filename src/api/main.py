from contextlib import asynccontextmanager
import os
from typing import Any
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from langgraph.types import Command
import pandas as pd
from pydantic import BaseModel, Field

from src.agents.graph import build_aml_graph
from src.api.db_sqlserver import AuditRepository
from src.ml_engine.scorer import AMLTransactionScorer

load_dotenv()


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class TransactionEvaluateRequest(BaseModel):
    tx_id: str = Field(..., examples=["TX-LIVE-9001"])
    account_id: str = Field(..., examples=["ACC-1005"])
    amount: float = Field(..., gt=0, examples=[9450.0])
    currency: str = Field(default="USD", examples=["USD"])
    timestamp: str = Field(default="2026-12-03 02:15:00", examples=["2026-12-03 02:15:00"])
    counterparty_id: str = Field(default="CP-0042", examples=["CP-0042"])
    dest_country: str = Field(default="US", examples=["KY"])
    channel: str = Field(default="WIRE", examples=["WIRE"])
    force_agent_review: bool = Field(
        default=False,
        description="Force LangGraph agent investigation even if ML risk_tier is LOW.",
    )


class HumanReviewRequest(BaseModel):
    approved: bool = Field(..., description="True to approve SAR/escalation, False to reject.")
    reviewer_notes: str = Field(default="", description="Compliance officer review notes.")


# ---------------------------------------------------------------------------
# Application Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    scorer = AMLTransactionScorer()
    audit_repo = AuditRepository()
    compliance_graph = build_aml_graph()

    app.state.scorer = scorer
    app.state.audit_repo = audit_repo
    app.state.graph = compliance_graph
    app.state.transactions_df = pd.read_csv("data/raw/transactions.csv")
    app.state.accounts_df = pd.read_csv("data/raw/accounts.csv")

    yield

    audit_repo.engine.dispose()
    scorer.engine.dispose()


app = FastAPI(
    title="AML Regulatory Intelligence & Compliance API",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    repo: AuditRepository = request.app.state.audit_repo
    return {
        "status": "ok",
        "database_connected": repo.ping(),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    }


@app.post("/api/v1/transactions/evaluate")
def evaluate_transaction(payload: TransactionEvaluateRequest, request: Request) -> dict[str, Any]:
    scorer: AMLTransactionScorer = request.app.state.scorer
    repo: AuditRepository = request.app.state.audit_repo
    graph = request.app.state.graph

    tx_dict = payload.model_dump()
    force_review = tx_dict.pop("force_agent_review", False)

    ml_result = scorer.score_transaction(tx_dict,request.app.state.transactions_df,request.app.state.accounts_df)
    risk_tier = ml_result.get("risk_tier", "LOW")

    case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
    thread_id = f"thread-{uuid.uuid4().hex[:8]}"

    # Auto-close LOW risk transactions unless force_agent_review=True
    if risk_tier == "LOW" and not force_review:
        return repo.create_case(
            case_id=case_id,
            thread_id=thread_id,
            tx=tx_dict,
            ml_result=ml_result,
            assessment=None,
            interrupt_payload=None,
            workflow_status="AUTO_CLOSED_LOW_RISK",
        )

    # Build AMLWorkflowState matching src/agents/graph.py
    tx_summary = (
        f"Transaction {tx_dict['tx_id']} on account {tx_dict['account_id']} for "
        f"{tx_dict['amount']} {tx_dict.get('currency', 'USD')} via {tx_dict.get('channel', 'WIRE')} "
        f"to destination country {tx_dict.get('dest_country', 'US')} "
        f"(counterparty {tx_dict.get('counterparty_id', 'UNKNOWN')}). "
        f"ML risk tier: {risk_tier}, top drivers: {', '.join(ml_result.get('top_drivers', []))}."
    )

    initial_state = {
        "alert_id": case_id,
        "transaction_summary": tx_summary,
        "anomaly_score": float(ml_result.get("anomaly_score", 0.0)),
        "retrieved_regulatory": [],
        "retrieved_sop": [],
        "assessment": None,
        "human_decision": None,
        "reviewer_notes": None,
        "status": "NEW",
    }

    config = {"configurable": {"thread_id": thread_id}}
    paused_state = graph.invoke(initial_state, config=config)

    interrupt_raw = paused_state.get("__interrupt__")
    interrupt_payload = (
        [item.value if hasattr(item, "value") else str(item) for item in interrupt_raw]
        if interrupt_raw
        else None
    )

    return repo.create_case(
        case_id=case_id,
        thread_id=thread_id,
        tx=tx_dict,
        ml_result=ml_result,
        assessment=paused_state.get("assessment"),
        interrupt_payload=interrupt_payload,
        workflow_status="PENDING_HUMAN_APPROVAL",
    )


@app.get("/api/v1/cases")
def list_cases(request: Request, status: str | None = None, limit: int = 50) -> dict[str, Any]:
    repo: AuditRepository = request.app.state.audit_repo
    cases = repo.list_cases(status=status, limit=limit)
    return {"count": len(cases), "cases": cases}


@app.get("/api/v1/cases/{case_id}")
def get_case(case_id: str, request: Request) -> dict[str, Any]:
    repo: AuditRepository = request.app.state.audit_repo
    graph = request.app.state.graph

    case = repo.get_case(case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")

    snapshot = graph.get_state({"configurable": {"thread_id": case["thread_id"]}})
    case["graph_next_nodes"] = list(snapshot.next) if snapshot and snapshot.next else []
    return case


@app.post("/api/v1/cases/{case_id}/approve")
def approve_case(case_id: str, review: HumanReviewRequest, request: Request) -> dict[str, Any]:
    repo: AuditRepository = request.app.state.audit_repo
    graph = request.app.state.graph

    existing = repo.get_case(case_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found.")

    decision_label = "APPROVED" if review.approved else "REJECTED"
    config = {"configurable": {"thread_id": existing["thread_id"]}}

    final_state = graph.invoke(
        Command(resume={"decision": decision_label, "notes": review.reviewer_notes}),
        config=config,
    )

    updated = repo.record_human_decision(
        case_id=case_id,
        approved=review.approved,
        reviewer_notes=review.reviewer_notes,
        final_status=final_state.get("status", decision_label),
        updated_assessment=final_state.get("assessment"),
    )
    return updated