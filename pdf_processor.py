"""PDF text extraction and sentence-aware chunking."""
import re

import pymupdf as fitz


def clean_text(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)             # re-join hyphenated line breaks
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)       # single newline -> space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(pdf_file):
    data = pdf_file.getvalue() if hasattr(pdf_file, "getvalue") else pdf_file.read()
    document = fitz.open(stream=data, filetype="pdf")
    pages = []
    try:
        for number, page in enumerate(document, start=1):
            pages.append({"page": number, "content": clean_text(page.get_text("text"))})
    finally:
        document.close()
    return pages


def _split_units(text, max_len):
    """Split text into sentence-sized units, hard-splitting any oversized one."""
    units = []
    for paragraph in re.split(r"\n{2,}", text):
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            sentence = sentence.strip()
            while len(sentence) > max_len:
                units.append(sentence[:max_len])
                sentence = sentence[max_len:]
            if sentence:
                units.append(sentence)
    return units


def _make_chunk(chunk_id, current):
    pages = [p for _, p in current]
    return {
        "id": chunk_id,
        "page": min(pages),
        "page_end": max(pages),
        "content": " ".join(u for u, _ in current),
    }


def create_chunks(pages, chunk_size=1000, overlap=200):
    """Chunk on sentence boundaries. Chunks may span page breaks, so
    information split across two pages is no longer cut in half."""
    units = [(u, p["page"]) for p in pages for u in _split_units(p["content"], chunk_size)]

    chunks, current, length = [], [], 0
    for unit, page in units:
        if current and length + len(unit) + 1 > chunk_size:
            chunks.append(_make_chunk(len(chunks), current))
            # carry the last few sentences forward as overlap
            keep, kept = [], 0
            for u in reversed(current):
                if kept + len(u[0]) > overlap:
                    break
                keep.insert(0, u)
                kept += len(u[0]) + 1
            current, length = keep, kept
        current.append((unit, page))
        length += len(unit) + 1

    if current:
        chunks.append(_make_chunk(len(chunks), current))
    return chunks


def page_label(chunk):
    if chunk["page"] == chunk["page_end"]:
        return str(chunk["page"])
    return f"{chunk['page']}-{chunk['page_end']}"
