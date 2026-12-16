"""Attached documents: PDF / DOCX upload checks, Markdown conversion
(MarkItDown), and the excerpts the agent's ``read_document`` tool returns.

Each browser has at most one attached document, held in memory. It is
converted once on upload; a question then reads only the best-matching
passages (simple keyword scoring), so a long document never floods a small
model's context.
"""

import io
import math
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePath

from app import config

KINDS = {".pdf": "pdf", ".docx": "docx"}
KIND_LABELS = {"pdf": "PDF", "docx": "Word"}
UNSUPPORTED_TYPE = "Only PDF and DOCX documents are supported."
MAX_UNZIPPED_BYTES = 100_000_000  # a DOCX is a zip: refuse zip bombs before unpacking
CHUNK_CHARS = 1200
STOPWORDS = frozenset(
    "a an and are as at be but by can could did do does for from had has have how i if in into "
    "is it its me my of on or our so than that the their them then there these they this to was "
    "we were what when where which who whom why will with would you your about tell say says "
    "said document file pdf docx doc please".split()
)


class DocumentError(ValueError):
    """An upload we can't use. The message is shown to the user as is."""

    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Document:
    name: str
    kind: str  # "pdf" | "docx"
    markdown: str
    size_bytes: int
    chunks: tuple[str, ...] = field(default=(), repr=False)

    @property
    def label(self) -> str:
        return KIND_LABELS[self.kind]

    @property
    def title(self) -> str:
        """The file name as it should be spoken: no extension or separators."""
        stem = re.sub(r"[\s_.\-]+", " ", PurePath(self.name).stem).strip()
        return stem[:80] or "untitled"

    @property
    def ready_message(self) -> str:
        return f"Your {self.label} document, {self.title}, is ready. You can ask me anything about it."

    def summary(self) -> dict:
        return {"name": self.name, "kind": self.kind, "chars": len(self.markdown),
                "sizeBytes": self.size_bytes}


def max_bytes() -> int:
    return int(config.DOCUMENT_MAX_MB * 1024 * 1024)


def too_large_message() -> str:
    return f"The document is larger than {config.DOCUMENT_MAX_MB:g} MB."


def detect_kind(name: str, data: bytes) -> str:
    """Check the upload's name, size and content; returns "pdf" or "docx"."""
    kind = KINDS.get(PurePath(name).suffix.lower())
    if kind is None:
        raise DocumentError(UNSUPPORTED_TYPE, status=415)
    if not data:
        raise DocumentError("The file is empty.")
    if len(data) > max_bytes():
        raise DocumentError(too_large_message(), status=413)
    if kind == "pdf" and b"%PDF-" not in data[:1024]:
        raise DocumentError("This file is not a valid PDF.", status=415)
    if kind == "docx":
        _check_docx(data)
    return kind


def _check_docx(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
    except zipfile.BadZipFile:
        raise DocumentError("This file is not a valid DOCX document.", status=415) from None
    if "word/document.xml" not in {info.filename for info in infos}:
        raise DocumentError("This file is not a valid DOCX document.", status=415)
    if sum(info.file_size for info in infos) > MAX_UNZIPPED_BYTES:
        raise DocumentError("This DOCX document is too large once unpacked.", status=413)


def to_markdown(data: bytes, kind: str) -> str:
    from markitdown import MarkItDown, StreamInfo  # heavy; only needed on upload

    result = MarkItDown(enable_plugins=False).convert_stream(
        io.BytesIO(data), stream_info=StreamInfo(extension=f".{kind}"))
    return result.text_content or ""


def load_document(name: str, data: bytes) -> Document:
    """Validate and convert an upload. Blocking (conversion takes a few seconds
    for a large PDF): call it from a thread."""
    name = PurePath(name.replace("\\", "/")).name[:200]
    kind = detect_kind(name, data)
    try:
        markdown = to_markdown(data, kind)
    except Exception as exc:
        raise DocumentError(f"Couldn't read this {KIND_LABELS[kind]} document "
                            f"({type(exc).__name__}).") from exc
    markdown = clean_markdown(markdown)
    if not re.search(r"\w", markdown):
        raise DocumentError("No readable text found in this document "
                            "(scanned or image-only PDFs aren't supported).")
    return make_document(name, kind, markdown, len(data))


def make_document(name: str, kind: str, markdown: str, size_bytes: int) -> Document:
    return Document(name=name, kind=kind, markdown=markdown, size_bytes=size_bytes,
                    chunks=tuple(chunk_markdown(markdown)))


def clean_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_markdown(markdown: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split into ~``size``-character passages on paragraph boundaries. A passage
    that starts mid-section is prefixed with its section heading."""
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    heading = ""

    def flush() -> None:
        nonlocal current, length
        if current:
            chunks.append("\n\n".join(current))
        current, length = [], 0

    for para in markdown.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            heading = para.splitlines()[0]
            flush()
        pieces = [para[i:i + size] for i in range(0, len(para), size)]
        for piece in pieces:
            if length + len(piece) > size and current != [heading]:
                flush()
            if not current and heading and not piece.startswith("#"):
                current.append(heading)
                length += len(heading)
            current.append(piece)
            length += len(piece) + 2
    flush()
    return chunks


def _terms(text: str) -> list[str]:
    out = []
    for word in re.findall(r"\w+", text.lower()):
        if len(word) < 2 or word in STOPWORDS:
            continue
        out.append(word[:-1] if len(word) > 4 and word.endswith("s") else word)
    return out


def rank_chunks(chunks: tuple[str, ...], query: str) -> list[int]:
    """Indices of the passages that mention the query's terms, best first."""
    terms = set(_terms(query))
    if not terms:
        return []
    counts = [Counter(t for t in _terms(chunk) if t in terms) for chunk in chunks]
    df = Counter(t for c in counts for t in c)
    idf = {t: math.log(1 + len(chunks) / df[t]) for t in df}
    scores = [sum((1 + math.log(n)) * idf[t] for t, n in c.items()) for c in counts]
    return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])


def excerpt(document: Document, query: str = "", max_chars: int | None = None) -> str:
    """What read_document returns: the whole text if it fits, else the passages
    most relevant to ``query`` (in document order), else the beginning."""
    max_chars = max_chars or config.DOCUMENT_EXCERPT_CHARS
    head = (f"Attached {document.label} document {document.name!r} "
            f"({len(document.markdown):,} characters)")
    if len(document.markdown) <= max_chars:
        return f"{head}, full text:\n\n{document.markdown}"

    picked: list[int] = []
    used = 0
    for i in rank_chunks(document.chunks, query):
        if used + len(document.chunks[i]) > max_chars:
            continue
        picked.append(i)
        used += len(document.chunks[i]) + 7
    if picked:
        body = "\n\n[...]\n\n".join(document.chunks[i] for i in sorted(picked))
        return f"{head}; the passages most relevant to {query.strip()!r}:\n\n{body}"

    note = f"nothing matched {query.strip()!r}, so " if query.strip() else ""
    beginning = document.markdown[:max_chars].rsplit("\n", 1)[0] or document.markdown[:max_chars]
    return (f"{head}; {note}here is the beginning (ask about a specific topic to read "
            f"other parts):\n\n{beginning}")
