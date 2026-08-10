"""
Loads a knowledge base made of MIXED file types (.pdf, .docx, .txt, .md, .csv)
from a single file or a directory, and splits it into overlapping text chunks
ready for (a) test-set generation and (b) grounding RAGAS's context metrics.
"""
import csv
import os
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader
from docx import Document as DocxDocument


@dataclass
class Chunk:
    chunk_id: str
    source: str
    content: str


# ---------- per-format text extraction ----------

def _read_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: str) -> str:
    doc = DocxDocument(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _read_csv(path: str) -> str:
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if header:
                pairs = ", ".join(f"{h}: {v}" for h, v in zip(header, row))
                rows.append(pairs)
            else:
                rows.append(", ".join(row))
    return "\n".join(rows)


_EXTRACTORS = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".txt": _read_txt,
    ".md": _read_txt,
    ".csv": _read_csv,
}


def load_raw_documents(path: str) -> List[tuple]:
    """Returns list of (source_filename, raw_text) for every supported file
    found at `path` (a single file or a directory, scanned non-recursively
    one level deep plus root)."""
    files = []
    if os.path.isdir(path):
        for root, _, names in os.walk(path):
            for name in names:
                files.append(os.path.join(root, name))
    else:
        files.append(path)

    docs = []
    for fp in files:
        ext = os.path.splitext(fp)[1].lower()
        extractor = _EXTRACTORS.get(ext)
        if not extractor:
            continue
        try:
            text = extractor(fp)
            if text and text.strip():
                docs.append((os.path.basename(fp), text))
        except Exception as e:
            print(f"[kb_loader] WARNING: failed to read {fp}: {e}")
    return docs


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
    """Simple sliding-window character chunker. Good enough for eval/testset
    generation; swap in a smarter splitter if your KB has heavy structure."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == n:
            break
        start = end - overlap
    return chunks


def load_knowledge_base(path: str, chunk_size: int = 1000, overlap: int = 150) -> List[Chunk]:
    """Top-level entry point: mixed-format directory/file -> list[Chunk]."""
    raw_docs = load_raw_documents(path)
    if not raw_docs:
        raise ValueError(
            f"No supported files found at '{path}'. Supported: "
            f"{', '.join(_EXTRACTORS.keys())}"
        )

    all_chunks: List[Chunk] = []
    for source, text in raw_docs:
        pieces = chunk_text(text, chunk_size, overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append(Chunk(chunk_id=f"{source}::{i}", source=source, content=piece))

    print(f"[kb_loader] Loaded {len(raw_docs)} file(s) -> {len(all_chunks)} chunk(s)")
    return all_chunks
