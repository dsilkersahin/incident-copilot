"""Structure-aware chunking for runbooks and postmortems.

The baseline used a fixed-size sentence splitter, which cut numbered procedures in
half and lost which section a chunk came from. Here we:

1. split on markdown headings and remember the heading path ("Runbook > Mitigation"),
2. keep a section whole when it fits in CHUNK_MAX_WORDS,
3. otherwise pack whole paragraphs / list items into chunks with word overlap,
4. prefix each chunk with its title + section ("contextual chunk headers"), which
   helps both BM25 and embeddings match questions like "how do I mitigate X".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ingest.loaders import Document

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
# A new block starts at a blank line or at a numbered / bulleted list item.
ITEM_RE = re.compile(r"^\s*(\d+\.|[-*])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str  # the raw section text
    metadata: dict = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        """Text that gets embedded / BM25-indexed: header context + body."""
        header = f"{self.title} > {self.section}" if self.section else self.title
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "section": self.section,
            "text": self.text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def _split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (document title, [(section_name, section_body), ...])."""
    title = ""
    sections: list[tuple[str, list[str]]] = []
    current_name = ""
    current_lines: list[str] = []
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            level, name = len(m.group(1)), m.group(2)
            if level == 1 and not title:
                title = name
                continue
            sections.append((current_name, current_lines))
            current_name, current_lines = name, []
        elif line.strip() == "---":  # horizontal rules carry no content
            continue
        else:
            current_lines.append(line)
    sections.append((current_name, current_lines))
    cleaned = [(n, "\n".join(ls).strip()) for n, ls in sections]
    return title, [(n, b) for n, b in cleaned if b]


def _blocks(body: str) -> list[str]:
    """Split a section into paragraphs / list items, keeping item continuation lines."""
    blocks: list[list[str]] = []
    for line in body.splitlines():
        if not line.strip():
            if blocks and blocks[-1]:
                blocks.append([])
            continue
        is_new_item = bool(ITEM_RE.match(line)) and not line.startswith(("   ", "\t"))
        if not blocks or not blocks[-1] or is_new_item:
            blocks.append([line])
        else:
            blocks[-1].append(line)
    return ["\n".join(b) for b in blocks if b]


def _pack(blocks: list[str], max_words: int, overlap_words: int) -> list[str]:
    chunks: list[list[str]] = [[]]
    for block in blocks:
        current = chunks[-1]
        words = sum(len(b.split()) for b in current)
        if current and words + len(block.split()) > max_words:
            # carry trailing blocks as overlap so a step's context isn't lost
            carry: list[str] = []
            for prev in reversed(current):
                if sum(len(b.split()) for b in carry) + len(prev.split()) > overlap_words:
                    break
                carry.insert(0, prev)
            chunks.append(carry + [block])
        else:
            current.append(block)
    return ["\n".join(c) for c in chunks if c]


def chunk_document(doc: Document, max_words: int, overlap_words: int) -> list[Chunk]:
    title, sections = _split_sections(doc.text)
    title = title or doc.doc_id
    out: list[Chunk] = []
    for section, body in sections:
        pieces = [body] if len(body.split()) <= max_words else _pack(_blocks(body), max_words, overlap_words)
        for piece in pieces:
            out.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{len(out)}",
                    doc_id=doc.doc_id,
                    title=title,
                    section=section,
                    text=piece,
                    metadata=dict(doc.metadata),
                )
            )
    return out


def chunk_documents(docs: list[Document], max_words: int, overlap_words: int) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_words, overlap_words)]
