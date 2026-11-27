"""Markdown-heading-aware chunker (~700 chars, 100 chars overlap, NFKC)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CHUNK_CHARS = 700
OVERLAP_CHARS = 100
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_INVISIBLE_RE = re.compile("[​-‏‪-‮⁠-⁤﻿]")


@dataclass(frozen=True)
class Chunk:
    source: str  # document file name
    title: str  # heading path ("A > B"), or the file stem
    text: str

    @property
    def embed_text(self) -> str:
        return f"{self.title}\n{self.text}"


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    return text


def _split_long(paragraph: str, size: int) -> list[str]:
    """Split an over-long paragraph on sentence/word boundaries."""
    words = paragraph.split()
    out: list[str] = []
    cur = ""
    for w in words:
        while len(w) > size:  # a single huge token
            if cur:
                out.append(cur)
                cur = ""
            out.append(w[:size])
            w = w[size:]
        if cur and len(cur) + 1 + len(w) > size:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        out.append(cur)
    return out


def _tail(text: str, overlap: int) -> str:
    """Last ~overlap chars of text, starting on a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    cut = text[-overlap:]
    space = cut.find(" ")
    return cut[space + 1:] if 0 <= space < len(cut) - 1 else cut


def _pack(paragraphs: list[str], size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    for p in paragraphs:
        pieces.extend(_split_long(p, size - overlap - 1) if len(p) > size - overlap - 1 else [p])
    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + 2 + len(piece) > size:
            chunks.append(cur)
            carry = _tail(cur, overlap)
            cur = f"{carry}\n\n{piece}" if carry else piece
        else:
            cur = f"{cur}\n\n{piece}" if cur else piece
    if cur and (not chunks or cur != _tail(chunks[-1], overlap)):
        chunks.append(cur)
    return chunks


def chunk_text(text: str, source: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[Chunk]:
    """Split a document into chunks. Sections follow Markdown headings (the
    heading path is the chunk title); paragraphs inside a section are packed up
    to `size` chars, consecutive chunks of a section overlap by ~`overlap`."""
    stem = source.rsplit(".", 1)[0] if "." in source else source
    path: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []  # (title, paragraphs)
    para: list[str] = []
    current: list[str] = []
    title = stem
    in_fence = False

    def flush_para() -> None:
        if para:
            joined = " ".join(" ".join(l.split()) for l in para).strip()
            if joined:
                current.append(joined)
            para.clear()

    def flush_section() -> None:
        flush_para()
        if current:
            sections.append((title, list(current)))
            current.clear()

    for line in normalise(text).split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING_RE.match(line)
        if m:
            flush_section()
            level = len(m.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, m.group(2).strip()))
            title = " > ".join(t for _, t in path)
        elif not line.strip():
            flush_para()
        else:
            para.append(line)
    flush_section()

    chunks: list[Chunk] = []
    for sec_title, paragraphs in sections:
        for body in _pack(paragraphs, size, overlap):
            chunks.append(Chunk(source, sec_title, body))
    return chunks
