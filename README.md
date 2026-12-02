# Aerospace Compliance RAG Assistant

Local-first RAG application for searching public aviation/aerospace PDF documents and answering with page-level evidence citations.

> Educational research software only. Not an approved regulatory interpretation system. Never use it to make airworthiness, maintenance, dispatch, compliance, or safety decisions. Verify every statement against the current official publication and qualified professionals.

## Features
- PDF extraction with page metadata (PyMuPDF)
- Overlapping text chunking
- BM25 lexical + Sentence Transformers dense retrieval
- Qdrant vector store and Reciprocal Rank Fusion
- Optional cross-encoder reranking
- Local Ollama LLM generation with evidence-grounding prompt
- FastAPI backend and Streamlit UI
- Simple retrieval evaluation harness and pytest tests

## Architecture
```text
Public PDFs -> PDF extraction -> chunks + metadata
                         |-> BM25 index
                         |-> embeddings -> Qdrant
Question -> BM25 + dense retrieval -> RRF -> optional reranker
         -> Ollama grounded generation -> answer + source passages
         -> FastAPI / Streamlit
```

## Quick start (Windows PowerShell)
1. Install Python 3.11, Docker Desktop, and (optionally) Ollama.
2. Create environment:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
3. Start Qdrant:
```powershell
docker compose up -d qdrant
```
4. Optional local LLM:
```powershell
ollama pull llama3.2:3b
```
Ensure Ollama is running. Default endpoint is `http://localhost:11434`.
5. Put permitted public PDFs into `data/raw/`. Record title, official URL, revision and retrieval date in `data/SOURCES.md`.
6. Ingest:
```powershell
python -m src.ingestion.pipeline --input-dir data/raw
```
The first ingestion downloads the embedding model from Hugging Face.
7. Start API:
```powershell
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```
8. In another terminal start UI:
```powershell
streamlit run dashboard/app.py
```

## Official document starting points
- FAA Dynamic Regulatory System: https://drs.faa.gov/
- FAA Advisory Circulars: https://www.faa.gov/regulations_policies/advisory_circulars
- FAA SAIBs: https://www.faa.gov/aircraft/safety/alerts/SAIB
- Federal Register FAA documents: https://www.federalregister.gov/agencies/federal-aviation-administration
- NTSB aviation investigations: https://www.ntsb.gov/investigations/Pages/aviation.aspx

The project does not scrape these sites automatically. Download documents manually from official sources and comply with their terms.

## API
`POST /ask`
```json
{"question":"What inspection action does this document describe?","top_k":5}
```
Response includes `answer`, `abstained`, and retrieved `sources` with filename, page and chunk ID. `GET /health` checks API liveness. API ingestion is disabled by default; use the CLI.

## Evaluation
Add expert-reviewed question records to `data/evaluation/questions.jsonl`:
```json
{"question":"What inspection interval is stated?","expected_terms":["inspection","hours"],"source_contains":"AD"}
```
Run:
```powershell
python -m src.evaluation.evaluate --input data/evaluation/questions.jsonl
```
This is a basic heuristic retrieval check, not a validated RAG benchmark.

## Tests
```powershell
pytest -q
```
Tests use mocks and do not require Qdrant/Ollama/model downloads.

## Main settings
See `.env.example`: Qdrant URL/collection, embedding model, optional reranker, Ollama URL/model, chunk size/overlap, and retrieval count.

## Limitations and safety
- Scanned PDFs need OCR; this starter extracts embedded text only.
- LLM citations are not independently verified. Inspect the returned passages and original PDF.
- Ingestion should be rerun when documents change. Remove stale Qdrant vectors when replacing/deleting sources.
- Do not expose publicly without authentication, rate limiting, access controls and security review.
- No determination of applicability, compliance, legal obligations, or maintenance action is provided.
