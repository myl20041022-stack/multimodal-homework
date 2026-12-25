"""PDF text extraction and chunking utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import logging
import re

from pypdf import PdfReader

from .config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_PAGES_FOR_CLASSIFICATION

logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass
class TextChunk:
    """A single chunk extracted from a PDF page."""

    text: str
    page: int  # 1-indexed page number
    chunk_index: int


def _clean_text(raw: str) -> str:
    """Normalize whitespace and strip null/control characters."""
    if not raw:
        return ""
    raw = raw.replace("\x00", " ")
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def extract_pages(pdf_path: Path, max_pages: int | None = None) -> List[Tuple[int, str]]:
    """Extract cleaned text from a PDF file page by page.

    Returns a list of (page_number_1_indexed, text) tuples.
    """
    reader = PdfReader(str(pdf_path))
    pages: List[Tuple[int, str]] = []
    limit = len(reader.pages) if max_pages is None else min(len(reader.pages), max_pages)

    for idx in range(limit):
        try:
            text = reader.pages[idx].extract_text() or ""
        except Exception:
            text = ""
        cleaned = _clean_text(text)
        if cleaned:
            pages.append((idx + 1, cleaned))
    return pages


def extract_classification_text(
    pdf_path: Path,
    max_pages: int = MAX_PAGES_FOR_CLASSIFICATION,
    max_chars: int = 6000,
) -> str:
    """Extract title, abstract and the opening introduction for classification."""
    pages = extract_pages(pdf_path, max_pages=max_pages)
    if not pages:
        return pdf_path.stem.replace("_", " ").replace("-", " ")
    first_page = pages[0][1]
    combined = "\n\n".join(text for _, text in pages)
    lines = first_page.splitlines()
    # Prefer the abstract and introduction as semantic evidence; use title lines
    # only to supplement. This is robust to arXiv stamps, wrapped titles and
    # reports whose headers precede the title.
    match = re.search(r"(?:^|\n)\s*abstract\s*[\n:.—–-]*", first_page, re.IGNORECASE)
    if not match:
        inline = re.search(r"\babstract\s+[A-Z]", first_page, re.IGNORECASE)
        if inline:
            match = inline
    title_lines = [line.strip() for line in lines[:8] if len(line.strip()) >= 3]
    if match and match.start() > 0:
        remainder = first_page[match.start():]
        stop = re.search(r"\n\s*(?:1\s+)?(?:introduction|keywords|index terms)\b", remainder, re.IGNORECASE)
        if stop and stop.start() > 80:
            abstract = remainder[:stop.start()]
            following = remainder[stop.start():]
            continued = False
        else:
            abstract = remainder
            following = ""
            continued = False
            if len(remainder) < 650 and len(pages) > 1:
                # Short abstracts can wrap onto the next page; include that page
                # until a real introduction heading appears, without duplication.
                following = "\n" + pages[1][1]
                continued = True
        title = " ".join(title_lines[:3])
        excerpt = f"{title}\n{abstract}{following}"
        if continued:
            excerpt += "\n\n" + "\n\n".join(text for _, text in pages[2:])
        else:
            excerpt += "\n\n" + "\n\n".join(text for _, text in pages[1:])
    else:
        excerpt = combined
    return excerpt[:max_chars]


def chunk_pdf(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    max_chunks: int | None = None,
) -> List[TextChunk]:
    """Split a PDF's text into overlapping chunks preserving page numbers."""
    pages = extract_pages(pdf_path)
    chunks: List[TextChunk] = []
    chunk_idx = 0

    step = max(1, chunk_size - chunk_overlap)
    for page_num, page_text in pages:
        if len(page_text) <= chunk_size:
            chunks.append(TextChunk(text=page_text, page=page_num, chunk_index=chunk_idx))
            chunk_idx += 1
        else:
            start = 0
            while start < len(page_text):
                end = start + chunk_size
                piece = page_text[start:end].strip()
                if piece:
                    chunks.append(TextChunk(text=piece, page=page_num, chunk_index=chunk_idx))
                    chunk_idx += 1
                    if max_chunks is not None and chunk_idx >= max_chunks:
                        return chunks
                if end >= len(page_text):
                    break
                start += step
        if max_chunks is not None and chunk_idx >= max_chunks:
            break

    return chunks
