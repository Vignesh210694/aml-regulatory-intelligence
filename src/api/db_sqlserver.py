from datetime import datetime, timezone
import json
import os
from typing import Any
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

Base = declarative_base()


class ComplianceAuditLog(Base):
    __tablename__ = "aml_compliance_audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    case_id = Column(String(64), unique=True, index=True, nullable=False)
    thread_id = Column(String(64), index=True, nullable=False)
    tx_id = Column(String(64), index=True, nullable=False)
    account_id = Column(String(64), index=True, nullable=False)
    amount = Column(Float, nullable=False)
    dest_country = Column(String(16), nullable=False)
    channel = Column(String(32), nullable=False)

    ml_risk_tier = Column(String(16), nullable=False)
    ml_anomaly_score = Column(Float, nullable=False)
    ml_top_drivers_json = Column(Text, nullable=False)

    assessment_json = Column(Text, nullable=True)
    interrupt_payload_json = Column(Text, nullable=True)

    workflow_status = Column(String(40), index=True, nullable=False)
    human_approved = Column(Integer, nullable=True)  # 1 = approved, 0 = rejected, NULL = pending
    reviewer_notes = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), nullable=False)


def build_sqlserver_url() -> str:
    explicit_url = os.getenv("SQLSERVER_URL")
    if explicit_url:
        return explicit_url

    server = os.getenv("MSSQL_SERVER")
    database = os.getenv("MSSQL_DATABASE", "aml_compliance")
    username = os.getenv("MSSQL_USER")
    password = os.getenv("MSSQL_PASSWORD")
    driver = os.getenv("MSSQL_DRIVER", "ODBC Driver 18 for SQL Server")
    trust_cert = os.getenv("MSSQL_TRUST_SERVER_CERT", "yes")

    if server and username and password:
        odbc_str = (
            f"DRIVER={{{driver}}};"
            f"SERVER={server};"
            f"DATABASE={database};"
            f"UID={username};"
            f"PWD={password};"
            f"TrustServerCertificate={trust_cert};"
            f"Connection Timeout=10;"
        )
        return f"mssql+pyodbc:///?odbc_connect={quote_plus(odbc_str)}"

    return "sqlite:///./data/raw/aml_audit_dev.db"


class AuditRepository:
    def __init__(self, db_url: str | None = None) -> None:
        self.db_url = db_url or build_sqlserver_url()
        engine_kwargs: dict[str, Any] = {"pool_pre_ping": True}
        if self.db_url.startswith("mssql+pyodbc"):
            engine_kwargs.update({
                "pool_size": 5,
                "max_overflow": 10,
                "pool_recycle": 1800,
                "pool_use_lifo": True,
            })

        self.engine = create_engine(self.db_url, **engine_kwargs)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        Base.metadata.create_all(bind=self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    def create_case(
        self,
        case_id: str,
        thread_id: str,
        tx: dict[str, Any],
        ml_result: dict[str, Any],
        assessment: dict[str, Any] | None,
        interrupt_payload: Any | None,
        workflow_status: str,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        record = ComplianceAuditLog(
            case_id=case_id,
            thread_id=thread_id,
            tx_id=str(tx["tx_id"]),
            account_id=str(tx["account_id"]),
            amount=float(tx["amount"]),
            dest_country=str(tx.get("dest_country", "US")),
            channel=str(tx.get("channel", "WIRE")),
            ml_risk_tier=str(ml_result["risk_tier"]),
            ml_anomaly_score=float(ml_result["anomaly_score"]),
            ml_top_drivers_json=json.dumps(ml_result.get("top_drivers", [])),
            assessment_json=json.dumps(assessment) if assessment is not None else None,
            interrupt_payload_json=json.dumps(interrupt_payload) if interrupt_payload is not None else None,
            workflow_status=workflow_status,
            human_approved=None,
            reviewer_notes=None,
            reviewed_at=None,
            created_at=now,
            updated_at=now,
        )
        with self.SessionLocal() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            return self._to_dict(record)

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        with self.SessionLocal() as session:
            record = session.query(ComplianceAuditLog).filter(ComplianceAuditLog.case_id == case_id).first()
            return self._to_dict(record) if record else None

    def list_cases(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self.SessionLocal() as session:
            q = session.query(ComplianceAuditLog).order_by(ComplianceAuditLog.created_at.desc())
            if status:
                q = q.filter(ComplianceAuditLog.workflow_status == status)
            records = q.limit(limit).all()
            return [self._to_dict(r) for r in records]

    def record_human_decision(
        self,
        case_id: str,
        approved: bool,
        reviewer_notes: str,
        final_status: str,
        updated_assessment: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        with self.SessionLocal() as session:
            record = session.query(ComplianceAuditLog).filter(ComplianceAuditLog.case_id == case_id).first()
            if not record:
                return None
            record.human_approved = 1 if approved else 0
            record.reviewer_notes = reviewer_notes
            record.workflow_status = final_status
            record.reviewed_at = now
            record.updated_at = now
            if updated_assessment is not None:
                record.assessment_json = json.dumps(updated_assessment)
            session.commit()
            session.refresh(record)
            return self._to_dict(record)

    @staticmethod
    def _to_dict(record: ComplianceAuditLog) -> dict[str, Any]:
        return {
            "case_id": record.case_id,
            "thread_id": record.thread_id,
            "tx_id": record.tx_id,
            "account_id": record.account_id,
            "amount": record.amount,
            "dest_country": record.dest_country,
            "channel": record.channel,
            "ml_risk_tier": record.ml_risk_tier,
            "ml_anomaly_score": record.ml_anomaly_score,
            "ml_top_drivers": json.loads(record.ml_top_drivers_json or "[]"),
            "assessment": json.loads(record.assessment_json) if record.assessment_json else None,
            "interrupt_payload": json.loads(record.interrupt_payload_json) if record.interrupt_payload_json else None,
            "workflow_status": record.workflow_status,
            "human_approved": None if record.human_approved is None else bool(record.human_approved),
            "reviewer_notes": record.reviewer_notes,
            "reviewed_at": record.reviewed_at.isoformat() if record.reviewed_at else None,
            "created_at": record.created_at.isoformat() if record.created_at else None,
            "updated_at": record.updated_at.isoformat() if record.updated_at else None,
        }