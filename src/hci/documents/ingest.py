from pathlib import Path
import json
from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


def extract_document(path: Path) -> dict:
    """Extract text and provenance metadata from a PDF or plain-text file."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported document type: {suffix}")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [{"page": i + 1, "text": page.extract_text() or ""} for i, page in enumerate(reader.pages)]
        text = "\n\n".join(p["text"] for p in pages)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        pages = [{"page": 1, "text": text}]
    return {"document_id": path.stem, "filename": path.name, "file_type": suffix[1:], "text": text,
            "pages": pages, "source_path": str(path)}


def save_document_json(document: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
