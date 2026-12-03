# Aerospace Compliance RAG Assistant

A research-oriented Retrieval-Augmented Generation (RAG) application for searching a curated collection of public Federal Aviation Administration (FAA) publications and generating answers grounded in retrieved PDF passages with page-level source references.

**Live application:** https://aerospace-compliance-rag-assistant-9reyhvhyy9e4yam2z6wlzb.streamlit.app/  
**Backend API:** https://aerospace-compliance-rag-assistant-1.onrender.com/  
**API documentation:** https://aerospace-compliance-rag-assistant-1.onrender.com/docs

> [!IMPORTANT]
> **Educational and research use only.** This is an independent prototype. It is not FAA-approved and is not a legal interpretation, maintenance planning, airworthiness, or operational decision-support system. Do not use it to determine aircraft airworthiness, Airworthiness Directive (AD) applicability, regulatory compliance, maintenance actions, dispatch decisions, or return-to-service eligibility. Always consult the current official publication and qualified aviation/regulatory professionals.

## Overview

The application accepts a natural-language question, retrieves relevant passages from a curated FAA PDF collection, combines lexical and semantic search results, and sends the retrieved evidence to a configured language model. The response is presented with source filenames and PDF page references so users can inspect the underlying passages.

The deployed application uses **Streamlit**, **FastAPI**, **Qdrant**, **BM25**, **FastEmbed**, and **Google Gemini**. The project also contains a local Ollama generation integration and an optional CrossEncoder reranking implementation. The hosted deployment currently disables the CrossEncoder reranker to keep the API container lightweight.

## Live demo

Open the [Aerospace Compliance Assistant](https://aerospace-compliance-rag-assistant-9reyhvhyy9e4yam2z6wlzb.streamlit.app/).
<img width="1883" height="766" alt="image" src="https://github.com/user-attachments/assets/55e69694-b838-47a6-9b6c-4779cdd2bb1f" />

Example questions:
- What is the purpose of an FAA Advisory Circular?
- What is the purpose of a Special Airworthiness Information Bulletin?
- What information does an Airworthiness Directive contain?

Verify important statements against the cited official publication and its current revision.

## Key features

- **PDF extraction:** Extracts publication text and page metadata using PyMuPDF.
- **Page-aware chunking:** Retains source filename, title, document type, page number, and chunk identifier.
- **Dense semantic retrieval:** Uses `BAAI/bge-small-en-v1.5`.
- **Lexical retrieval:** Uses BM25 for exact terms, identifiers, and phrase matches.
- **Hybrid retrieval:** Combines dense and BM25 rankings using Reciprocal Rank Fusion (RRF).
- **Vector search:** Stores and searches dense vectors in Qdrant.
- **Optional reranking:** Supports a Sentence Transformers CrossEncoder; disabled in the hosted deployment.
- **Grounded generation:** Sends retrieved evidence to the configured generation provider and instructs it to abstain when evidence is insufficient.
- **Source references:** Resolves evidence IDs to source filenames and PDF pages.
- **Citation checks:** Checks citation formatting and whether referenced sources occur in retrieved evidence. This does not prove semantic support.
- **Safety controls:** Includes input guardrails and research-only instructions.
- **Evaluation and tests:** Includes retrieval/answer evaluation scripts and automated tests.

## Architecture

```mermaid
flowchart TD
    A[Public FAA PDF publications] --> B[PyMuPDF extraction]
    B --> C[Page-aware chunking]
    C --> D[Chunks and metadata]
    D --> E[BM25 lexical index]
    D --> F[FastEmbed / embedding model]
    F --> G[(Qdrant)]
    H[User question] --> I[Input guardrails]
    I --> J[BM25 search]
    I --> K[Dense search]
    E --> J
    G --> K
    J --> L[Reciprocal Rank Fusion]
    K --> L
    L --> M[Optional CrossEncoder reranking]
    M --> N[Retrieved evidence]
    N --> O[Gemini generation]
    O --> P[Answer with evidence IDs]
    P --> Q[Citation resolution and checks]
    Q --> R[FastAPI]
    R --> S[Streamlit dashboard]
```

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| PDF extraction | PyMuPDF |
| Embedding model | `BAAI/bge-small-en-v1.5` |
| Hosted embedding inference | FastEmbed / ONNX Runtime |
| Sparse retrieval | `rank-bm25` |
| Vector database | Qdrant |
| Hybrid ranking | Reciprocal Rank Fusion |
| Optional reranking | Sentence Transformers CrossEncoder |
| Hosted generation | Google Gemini API |
| Local generation integration | Ollama |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Containerization | Docker |
| Testing | pytest |

## Current document collection

The curated development collection contains seven FAA PDF files:

| Publication type | Files | Pages |
|---|---:|---:|
| Advisory Circulars (AC) | 2 | 64 |
| Airworthiness Directives (AD) | 2 | 11 |
| Special Airworthiness Information Bulletins (SAIB) | 3 | 6 |
| **Total** | **7** | **81** |

The existing indexed Qdrant collection contains 267 chunks. This is the current development index count and may change as documents and indexing configurations evolve.

Document-type labels are assigned by project-side metadata logic, not as an authoritative legal classification. Keep a source register with publication title, issuing authority, official URL, revision/date, and retrieval date. Verify the current version of every publication before relying on it.

## Repository layout

```text
.
├── dashboard/
│   ├── app.py
│   └── requirements.txt       # Streamlit frontend dependencies
├── data/
│   ├── raw/                   # Source PDFs (not necessarily committed)
│   ├── index/                 # Local retrieval indexes
│   └── evaluation/            # Benchmark questions and results
├── scripts/
│   ├── evaluate_answers.py
│   └── evaluate_retrieval.py
├── src/
│   ├── api/                   # FastAPI application
│   ├── generation/            # Gemini, Ollama, provider routing
│   ├── ingestion/             # PDF loading, chunking, indexing
│   ├── rag/                   # RAG chain, guardrails, citations
│   └── retrieval/             # BM25, dense, hybrid, reranking
├── tests/
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements-api.txt      # Lightweight hosted API dependencies
├── requirements.txt          # Full local/development dependencies
└── README.md
```

Some local data, indexes, environment files, and evaluation outputs may be excluded from version control. Check `.gitignore` before publishing.

## Deployment

The project is deployed as two services:

| Service | Platform | Purpose |
|---|---|---|
| Frontend | Streamlit Community Cloud | User interface |
| Backend | Render | RAG API, retrieval, and generation |
| Vector database | Qdrant Cloud | Dense-vector storage and search |
| LLM provider | Google Gemini API | Hosted answer generation |

### Frontend configuration

The Streamlit Community Cloud app runs `dashboard/app.py`. Configure this in **App settings → Secrets**:

```toml
API_BASE_URL = "https://aerospace-compliance-rag-assistant-1.onrender.com"
```

### Backend configuration

The Render service builds from the repository's `Dockerfile`, installs `requirements-api.txt`, and starts Uvicorn on the Render-provided `PORT`.

Typical hosted settings include:

```dotenv
GENERATION_PROVIDER=gemini
GEMINI_FALLBACK_TO_OLLAMA=false
ENABLE_RERANKER=false
ENABLE_API_INGEST=false
```

Configure the Qdrant connection and Gemini API key as protected Render environment variables. Exact variable names and defaults are defined in `src/config.py`. Never commit credentials.

The API exposes:
- `GET /` — service information.
- `GET /health` — health check.
- `POST /ask` — submit a question to the RAG pipeline.
- `POST /ingest` — ingestion endpoint, subject to API-ingestion configuration.

Interactive API documentation is available at `/docs` on the deployed backend.

### Deployment notes

- Render free services may sleep when inactive; the first request after inactivity can take longer.
- The hosted API uses FastEmbed to reduce the image footprint and avoid loading PyTorch for embedding inference.
- The hosted CrossEncoder reranker is disabled (`ENABLE_RERANKER=false`) to keep memory use manageable.
- Ollama is local and is not available inside the hosted Render container. Keep Gemini fallback to Ollama disabled in the hosted environment.
- Never expose `GEMINI_API_KEY`, `QDRANT_API_KEY`, or other secrets.
- The current hosted Qdrant collection contains an existing index. Do not ingest FastEmbed vectors into a collection containing vectors generated by a different embedding implementation/configuration without validating compatibility. For a full re-index, create a separate collection, reprocess all PDFs consistently, validate retrieval, and only then plan a controlled cutover. Do not delete the existing collection as an initial troubleshooting step.

## Run locally (Windows PowerShell)

### 1. Prerequisites

Install a compatible Python version, Git, and (if using local Qdrant) Docker Desktop with Docker Compose. Install Ollama only if using local generation. A Gemini API key is needed for Gemini generation.

### 2. Clone the repository

```powershell
git clone https://github.com/pskiran24/Aerospace-Compliance-RAG-Assistant.git
cd Aerospace-Compliance-RAG-Assistant
```

### 3. Create the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

```powershell
Copy-Item .env.example .env
code .env
```

Use `.env.example` and `src/config.py` as the source of truth for supported settings. Typical local settings may include:

```dotenv
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=aerospace_documents
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ENABLE_RERANKER=true
RETRIEVAL_CANDIDATES=30
DEFAULT_TOP_K=5

GENERATION_PROVIDER=gemini
GEMINI_MODEL=your-supported-gemini-model
GEMINI_RETRIES=2
GEMINI_FALLBACK_TO_OLLAMA=false
GEMINI_API_KEY=your_key_here

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:3b
```

These are example values. Confirm model names and settings against your current configuration and provider account. **Never commit `.env` or expose API keys.**

### 5. Start Qdrant

```powershell
docker compose up -d qdrant
```

If your installation uses the legacy executable, use `docker-compose up -d qdrant`. The local Qdrant REST endpoint is normally `http://localhost:6333`.

### 6. Add and ingest documents

Put permitted PDF publications under `data/raw/`. Use the ingestion pipeline in `src/ingestion/` to extract, chunk, embed, and index them. After changing source PDFs, rebuild or clean corresponding indexes so stale vectors and BM25 entries are not retained.

Use the same embedding model and compatible embedding implementation/configuration for all vectors in a collection. For an embedding migration, create a new collection and re-index the full corpus rather than mixing vector spaces.

### 7. Run the API and dashboard

Start the API in one terminal:

```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

API documentation: `http://127.0.0.1:8000/docs`

In a second terminal:

```powershell
.\.venv\Scripts\Activate.ps1
$env:API_BASE_URL="http://127.0.0.1:8000"
streamlit run dashboard/app.py
```

The local dashboard should point to the local API. The hosted dashboard uses the Streamlit secret described in the deployment section.

## Tests and evaluation

```powershell
python -m pytest -q
python -m scripts.evaluate_retrieval
python -m scripts.evaluate_answers
```

### Recorded development benchmark

The previously recorded eight-question answer benchmark produced:

| Metric | Result |
|---|---:|
| Questions executed successfully | 8 / 8 |
| Average key-point coverage | 49.58% |
| Expected-source coverage | 53.12% |
| Citation format/provenance validation | 8 / 8 (100%) |
| Average latency | 8.15 seconds |
| Automated tests | 31 passed |

These are small, project-specific development results, not independently validated performance claims or measurements of the current hosted deployment. Coverage values are heuristic. Citation validation checks reference formatting and whether cited sources occur in retrieved evidence; it does **not** prove that a citation semantically supports the associated claim. The benchmark did not record the generation provider per question, so these results must not be presented as Gemini-only results.

The live demonstration confirms that the deployed application can retrieve evidence and generate an answer with source references. It is not a formal accuracy or safety validation. Stronger evaluation requires a larger benchmark, domain-qualified review of factual correctness and citation support, abstention tests, and logging of provider/model version, prompt version, retrieval configuration, and latency.

## Known limitations and responsible use

- The curated document collection is small and may be incomplete, outdated, or missing relevant publications.
- Retrieval can miss relevant evidence or return passages that are related but insufficient.
- Language models can omit details, overgeneralize, or generate unsupported statements.
- Citation-format/provenance validation is not semantic entailment verification.
- Scanned or image-only PDFs may require OCR.
- The deployed reranker is disabled to reduce memory usage.
- Availability, API quotas, rate limits, model access, and pricing depend on external providers.
- The public API is not production-hardened. Authentication, authorization, rate limiting, monitoring, logging controls, and security review are needed before broader use.
- Do not upload confidential, export-controlled, proprietary, personal, or otherwise restricted aviation documents without authorization and appropriate system approval.

## Potential next improvements

- Per-request provider, model-version, fallback, and latency telemetry.
- Larger expert-reviewed benchmark with semantic answer and citation-support grading.
- Improved retrieval for AD-related questions without making aircraft-specific determinations.
- Document version tracking, source-register automation, and stale-index cleanup.
- OCR support and PDF extraction quality checks.
- API authentication, rate limiting, monitoring, and deployment hardening.
- Controlled re-indexing workflow for embedding-model changes.

## Disclaimer

This repository is an independent educational project and is not affiliated with, endorsed by, or approved by the Federal Aviation Administration (FAA), any aircraft manufacturer, or any aviation authority. FAA publications remain the authoritative source. Always consult the latest official document and qualified professionals.
