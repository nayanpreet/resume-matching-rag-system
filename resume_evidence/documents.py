"""Read resume files while retaining extracted text for quote checking."""
from dataclasses import asdict, dataclass
from io import BytesIO
import re
from pathlib import Path


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    section: str

    def to_dict(self):
        return asdict(self)


def extract_text(data: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if not data:
        raise DocumentError(f"{filename}: empty file")
    if len(data) > 10 * 1024 * 1024:
        raise DocumentError(f"{filename}: maximum supported file size is 10 MB")
    try:
        if ext == ".txt":
            text = data.decode("utf-8-sig")
        elif ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(data))
            text = "\n".join((page.extract_text(extraction_mode="layout") or "") for page in reader.pages)
        elif ext == ".docx":
            from docx import Document
            doc = Document(BytesIO(data))
            lines = []
            for item in doc.iter_inner_content():
                if hasattr(item, "rows"):
                    for row in item.rows:
                        lines.append(" | ".join(cell.text for cell in row.cells))
                else:
                    lines.append(item.text)
            text = "\n".join(lines)
        else:
            raise DocumentError("Supported formats: PDF, DOCX, TXT")
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Cannot read {filename}: {exc}") from exc
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    if len(text.strip()) < 35:
        raise DocumentError(f"{filename}: no readable resume text. Scanned PDFs need OCR, which this release does not include.")
    return text


def normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def quote_exists(quote: str, passage: str) -> bool:
    return bool(quote and quote.strip() and normalized(quote) in normalized(passage))


def _looks_like_heading(line: str) -> bool:
    s = line.strip(" :\t")
    if len(s) < 3 or len(s) > 58 or len(s.split()) > 6:
        return False
    if re.search(r"[@|•\d]{2,}|https?://", s) or s.startswith(("-", "*", "•")):
        return False
    # A heading signals layout; no domain-specific skill vocabulary is required.
    return (s.isupper() and len(s) >= 5) or bool(re.match(r"^[A-Z][a-zA-Z /&-]{2,45}:$", line.strip()))


def chunk_resume(text: str, max_chars: int = 440) -> list[Chunk]:
    """Section-aware, short evidence passages; long lines become overlapping slices.

    Each emitted chunk is an original substring, or a sequence of original lines.
    """
    chunks: list[Chunk] = []
    current_section = "General"
    # Preserve line boundaries; wrapped bullet text is kept in the same passage.
    buffer: list[str] = []
    counter = 0

    def push(block: str):
        nonlocal counter
        block = block.strip()
        if not block:
            return
        if len(block) <= max_chars:
            counter += 1
            chunks.append(Chunk(f"E{counter}", block, current_section))
        else:
            step = max(80, max_chars - 65)
            for start in range(0, len(block), step):
                sl = block[start : start + max_chars].strip()
                if sl:
                    counter += 1
                    chunks.append(Chunk(f"E{counter}", sl, current_section))
                if start + max_chars >= len(block):
                    break

    def flush():
        if buffer:
            push("\n".join(buffer))
            buffer.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
            continue
        if _looks_like_heading(line):
            flush()
            current_section = line.strip(" :")
            continue
        new_bullet = bool(re.match(r"^(?:[-*•●▪◦]|\d+[.)])\s+", line))
        # New bullets and distinct short non-bullet lines usually begin new facts.
        if buffer and (new_bullet or len("\n".join(buffer)) + len(line) + 1 > max_chars):
            flush()
        buffer.append(line)
    flush()
    if not chunks:
        raise DocumentError("No evidence passages found")
    return chunks
