import os
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_capstone import run_rag_decision

app = FastAPI(title="Loan RAG Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None


class AskResponse(BaseModel):
    approved: bool
    risk_score: int
    reason: str
    cited_sections: list[str]
    standalone_question: str
    session_id: str


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty")

    session_id = req.session_id or str(uuid.uuid4())

    try:
        decision, standalone_question = run_rag_decision(question, session_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"RAG pipeline failed: {exc}") from exc

    return AskResponse(
        approved=decision.approved,
        risk_score=decision.risk_score,
        reason=decision.reason,
        cited_sections=decision.cited_sections,
        standalone_question=standalone_question,
        session_id=session_id,
    )


@app.get("/health")
def health():
    return {"status": "ok"}


STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))
