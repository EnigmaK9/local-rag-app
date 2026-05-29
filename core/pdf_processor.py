"""Extracts text from PDF files using PyMuPDF."""

from pathlib import Path

import fitz


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Extract all text from a PDF file. Returns the full text as a string."""
    doc = fitz.open(file_path)
    pages: list[str] = []

    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text)

    doc.close()
    return "\n\n".join(pages)


def extract_text_from_pdf_with_metadata(file_path: str | Path) -> list[dict]:
    """Extract text from a PDF, returning per-page dicts with metadata."""
    doc = fitz.open(file_path)
    results: list[dict] = []

    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            results.append({
                "page": i + 1,
                "text": text,
                "source": str(file_path),
                "total_pages": len(doc),
            })

    doc.close()
    return results
