from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.config import settings
from src.rag.chain import answer_question

cfg = settings()
app = FastAPI(title=cfg.app_name, version="0.1.0",
              description="Evidence-grounded search over locally indexed public aviation PDFs.")

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)

class IngestRequest(BaseModel):
    pdf_paths: list[str]

@app.get("/")
def root():
    return {"service": cfg.app_name, "status": "running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/ask")
def ask(request: AskRequest):
    try:
        return answer_question(request.question, request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG request failed: {exc}") from exc

@app.post("/ingest")
def ingest(request: IngestRequest):
    if not cfg.enable_api_ingest:
        raise HTTPException(status_code=403, detail="API ingestion disabled; use CLI.")
    from src.ingestion.pipeline import ingest_paths
    paths = [Path(p).resolve() for p in request.pdf_paths]
    if any(not p.is_file() or p.suffix.lower() != ".pdf" for p in paths):
        raise HTTPException(status_code=400, detail="Paths must refer to existing PDF files.")
    try:
        return {"ingested_chunks": ingest_paths(paths)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
