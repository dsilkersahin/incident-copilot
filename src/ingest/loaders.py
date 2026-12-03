from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


@dataclass
class Document:
    doc_id: str  # path relative to the data dir, e.g. "runbooks/service-x-restart.md"
    text: str
    metadata: dict = field(default_factory=dict)


def _doc_type(rel_path: str) -> str:
    top = rel_path.split("/", 1)[0]
    return {"runbooks": "runbook", "postmortems": "postmortem"}.get(top, "doc")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Install `pypdf` to ingest PDF files.") from e
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def load_documents(data_dir: str) -> list[Document]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory {data_dir!r} does not exist.")
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8")
        elif suffix == ".pdf":
            text = _read_pdf(path)
        else:
            continue
        rel = path.relative_to(root).as_posix()
        docs.append(Document(doc_id=rel, text=text, metadata={"doc_type": _doc_type(rel)}))
    return docs
