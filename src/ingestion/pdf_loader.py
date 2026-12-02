
from pathlib import Path
import fitz
import re


def classify_document(filename, title, first_page_text):
    """
    Classify public FAA documents using their filename,
    PDF title, and first-page content.
    """

    combined = " ".join([
        filename or "",
        title or "",
        first_page_text or "",
    ]).lower()

    # Prioritize explicit document identifiers.
    if re.search(r"\bSAIB\b", combined) or "special airworthiness information bulletin" in combined:
        return "SAIB"

    if re.search(r"\bAC\s*[-_]?\s*\d{2,3}[-_]?\d+", combined) or "advisory circular" in combined:
        return "AC"

    if re.search(r"\bairworthiness directive\b", combined) or re.search(r"\bAD\s+\d{4}[-–]\d{4,5}\b", combined):
        return "AD"

    return "UNKNOWN"


def load_pdf_pages(pdf_path):
    path = Path(pdf_path)

    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError(f"Not an existing PDF: {path}")

    pages = []

    with fitz.open(path) as pdf:
        meta = pdf.metadata or {}

        title = meta.get("title") or path.stem

        first_page_text = (
            pdf[0].get_text("text")
            if len(pdf) > 0
            else ""
        )

        document_type = classify_document(
            path.name,
            title,
            first_page_text,
        )

        for number, page in enumerate(pdf, 1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "text": text,
                    "source": path.name,
                    "doc_id": title,
                    "title": title,
                    "document_type": document_type,
                    "page": number,
                })

    return pages
