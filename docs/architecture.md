# Architecture notes

BM25 and dense retrieval run independently. Reciprocal Rank Fusion combines ranked results without comparing raw scores. An optional cross-encoder reranks candidates. The LLM receives retrieved excerpts and is instructed to answer only from them.

The API returns source passages with filename, page and chunk ID. LLM citations are not independently validated; inspect the original PDF.

After deleting or replacing source PDFs, recreate the Qdrant collection before re-ingestion to remove stale vectors. The starter is for local use; do not expose it publicly without authentication, rate limits, access controls, secrets management and security review.
