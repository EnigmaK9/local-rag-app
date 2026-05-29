"""Splits documents into overlapping chunks for embedding."""

import re


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text into overlapping chunks using recursive separator-based splitting.

    Tries to split on paragraph breaks first, then sentences, then words.
    Falls back to character-level splitting.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks: list[str] = []
    _recursive_split(text, separators, 0, chunk_size, chunk_overlap, chunks)
    return chunks


def _recursive_split(
    text: str,
    separators: list[str],
    sep_index: int,
    chunk_size: int,
    chunk_overlap: int,
    output: list[str],
) -> None:
    if len(text) <= chunk_size:
        if text.strip():
            output.append(text)
        return

    if sep_index >= len(separators):
        # Force split by character as last resort
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                output.append(chunk)
        return

    separator = separators[sep_index]
    if separator == "":
        # Character-level fallback
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunk = text[i : i + chunk_size]
            if chunk.strip():
                output.append(chunk)
        return

    splits = text.split(separator)
    current = ""
    current_parts: list[str] = []

    for part in splits:
        candidate = current + (separator if current_parts else "") + part
        if len(candidate) <= chunk_size:
            current = candidate
            current_parts.append(part)
        else:
            if current.strip():
                _recursive_split(current, separators, sep_index + 1, chunk_size, chunk_overlap, output)
            current = part
            current_parts = [part]

    if current.strip():
        if len(current) <= chunk_size:
            output.append(current)
        else:
            _recursive_split(current, separators, sep_index + 1, chunk_size, chunk_overlap, output)


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict]:
    """Chunk a document and return a list of dicts with text and metadata."""
    chunks = chunk_text(text, chunk_size, chunk_overlap)
    return [
        {
            "text": chunk,
            "source": source,
            "chunk_index": i,
        }
        for i, chunk in enumerate(chunks)
    ]
