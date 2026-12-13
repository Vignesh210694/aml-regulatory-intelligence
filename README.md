# AML Regulatory Intelligence 

A two-stage banking compliance and anti-money laundering (AML) prototype combining classical machine learning risk scoring with a multi-agent Retrieval-Augmented Generation (RAG) workflow and human-in-the-loop approval.

## Architecture Overview
1. **Stage 1 - ML Risk & Anomaly Scoring:** Engineers rolling behavioral features with Pandas/NumPy and scores transactions using `IsolationForest` and `RandomForestClassifier` in Scikit-learn.
2. **Stage 2 - Multi-Agent RAG & Human Approval:** Routes flagged cases through a `LangGraph` workflow retrieving external regulations from `FAISS` and internal SOPs from `ChromaDB` using `Sentence Transformers`, returning a `Pydantic`-validated assessment and pausing for human review.
3. **API & Audit Layer:** Exposes REST endpoints via `FastAPI` and logs case states and human approvals to SQL Server / SQLite.

## Quick Start (Windows Command Prompt)
```cmd
.venv\Scripts\activate.bat
pip install -r requirements.txt
python src/ml_engine/generate_data.py
python -m src.ml_engine.train_models
python -m src.rag.ingest
.venv\Scripts\python.exe -m uvicorn src.api.main:app --reload --port 8000
```

## API Endpoints
- `GET /health` - Service and audit database health check
- `POST /api/v1/transactions/evaluate` - Score a transaction and trigger agent review for elevated risk
- `GET /api/v1/cases` - List compliance cases
- `GET /api/v1/cases/{case_id}` - Inspect case details, ML drivers, and pending review payload
- `POST /api/v1/cases/{case_id}/approve` - Resume LangGraph workflow with human approval decision
