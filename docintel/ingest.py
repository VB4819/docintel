"""Load PDF, DOCX, CSV, TXT and MD, then split with 9-field provenance."""
import csv
import hashlib
from pathlib import Path

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]  # 5-level recursive split
FORMATS = {".pdf", ".docx", ".csv", ".txt", ".md"}


def load_units(path: Path):
    """Yield (text, page, row). PDF keeps pages; CSV keeps rows."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        for n, page in enumerate(PdfReader(path).pages, 1):
            yield page.extract_text() or "", n, None
    elif ext == ".docx":
        from docx import Document
        d = Document(str(path))
        parts = [p.text for p in d.paragraphs]
        parts += [" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows]
        yield "\n".join(parts), None, None
    elif ext == ".csv":
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
            for n, rec in enumerate(csv.DictReader(f), 1):
                yield "; ".join(f"{k}: {v}" for k, v in rec.items()), None, n
    else:
        yield path.read_text(encoding="utf-8", errors="replace"), None, None


def ingest(folder: str) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=SEPARATORS,
        add_start_index=True)
    chunks = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in FORMATS:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        index = 0
        for text, page, row in load_units(path):
            if not text.strip():
                continue
            for d in splitter.create_documents([text]):
                start = d.metadata["start_index"]
                chunks.append({"text": d.page_content, "meta": {
                    "doc_id": digest[:12], "source": str(path.relative_to(folder)),
                    "format": path.suffix.lower()[1:], "page": page, "row": row,
                    "chunk_index": index, "start_char": start,
                    "end_char": start + len(d.page_content), "sha256": digest}})
                index += 1
    return chunks
