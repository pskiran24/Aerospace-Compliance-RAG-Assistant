
import argparse
from pathlib import Path

from src.config import settings
from src.ingestion.pdf_loader import load_pdf_pages
from src.ingestion.chunker import chunk_pages
from src.retrieval.bm25 import BM25Index
from src.retrieval.dense import upsert_chunks


def discover_pdfs(input_dir):
    """Discover all PDFs recursively inside the input directory."""
    root = Path(input_dir)

    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {root.resolve()}")

    return sorted(
        pdf for pdf in root.rglob("*.pdf")
        if pdf.is_file()
    )


def ingest_paths(paths):
    cfg = settings()
    new_chunks = []
    all_pages = []

    paths = [Path(path) for path in paths]

    for path in paths:
        print(f"Processing: {path.name}")

        pages = load_pdf_pages(path)
        all_pages.extend(pages)

        chunks = chunk_pages(
            pages,
            cfg.chunk_size,
            cfg.overlap,
        )

        print(f"  Extracted {len(pages)} pages and {len(chunks)} chunks")
        new_chunks.extend(chunks)

    if not new_chunks:
        print("No text chunks were extracted. Check whether the PDFs are scanned.")
        return 0

    # Store dense embeddings in Qdrant
    stored = upsert_chunks(new_chunks)

    # Build BM25 index from all supplied documents
    bm25_chunks = chunk_pages(
        all_pages,
        cfg.chunk_size,
        cfg.overlap,
    )

    BM25Index(bm25_chunks).save()

    print(f"\nDense vectors stored: {stored}")
    print(f"BM25 chunks indexed: {len(bm25_chunks)}")

    return len(new_chunks)


def main():
    parser = argparse.ArgumentParser(
        description="Ingest aerospace PDF documents into the RAG knowledge base."
    )

    parser.add_argument(
        "--input-dir",
        default="data/raw",
        help="Directory containing aerospace PDF documents.",
    )

    args = parser.parse_args()

    pdfs = discover_pdfs(args.input_dir)

    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {Path(args.input_dir).resolve()}"
        )

    print(f"Found {len(pdfs)} PDF documents.\n")

    total_chunks = ingest_paths(pdfs)

    print(
        f"\nIngestion complete: "
        f"{total_chunks} chunks from {len(pdfs)} PDFs."
    )


if __name__ == "__main__":
    main()
