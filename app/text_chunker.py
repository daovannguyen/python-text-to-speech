"""Encoding-safe text file reader and smart paragraph/sentence chunker for long texts."""

from __future__ import annotations

import re
from pathlib import Path

_ENCODINGS = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…。！？])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:\n])\s+")


def read_text_file(path: Path) -> str:
    """Read a text file with automatic encoding fallback and normalized newlines."""
    raw_bytes = path.read_bytes()
    text = ""
    for encoding in _ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    # Normalize line endings and collapse excessive blank lines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def natural_sort_key(path: Path) -> list[int | str]:
    """Natural sort key so chapter_2.txt comes before chapter_10.txt."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def split_text_chunks(text: str, max_chars: int = 2500) -> list[str]:
    """Split long text into natural chunks not exceeding max_chars without cutting mid-word."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized_block(paragraph, max_chars))
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def _split_oversized_block(block: str, max_chars: int) -> list[str]:
    """Split a paragraph that exceeds max_chars by sentences, then clauses, then words."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
    if len(sentences) > 1:
        return _pack_segments(sentences, max_chars, joiner=" ", fallback_splitter=_split_by_clauses)

    return _split_by_clauses(block, max_chars)


def _split_by_clauses(text: str, max_chars: int) -> list[str]:
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    if len(clauses) > 1:
        return _pack_segments(clauses, max_chars, joiner=" ", fallback_splitter=_split_by_words)

    return _split_by_words(text, max_chars)


def _split_by_words(text: str, max_chars: int) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for idx in range(0, len(word), max_chars):
                chunks.append(word[idx : idx + max_chars])
            continue

        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)

    return chunks


def _pack_segments(
    segments: list[str],
    max_chars: int,
    joiner: str,
    fallback_splitter,
) -> list[str]:
    chunks: list[str] = []
    current = ""

    for segment in segments:
        if len(segment) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(fallback_splitter(segment, max_chars))
            continue

        candidate = f"{current}{joiner}{segment}" if current else segment
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = segment

    if current:
        chunks.append(current)

    return chunks
