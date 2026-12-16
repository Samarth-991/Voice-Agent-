"""Attached documents: upload checks, Markdown excerpts, the read_document tool,
and how the agent is wired to it. Real PDF/DOCX conversion runs when
markitdown is installed; everything else uses a stand-in converter."""

import io
import re
import zipfile

import pytest

from app import config, documents
from app.agent.responder import agent_tools, build_prompt
from app.agent.tools import make_read_document
from app.documents import DocumentError, excerpt, load_document, make_document
from tests.doc_fixtures import make_docx, make_pdf

CODENAME_LINES = ["Project Atlas status report", "The project codename is BLUEBIRD.",
                  "Refunds are issued within 14 days of a request."]


def fake_to_markdown(data: bytes, kind: str) -> str:
    """Pulls the text back out of the fixtures, standing in for MarkItDown."""
    if kind == "pdf":
        lines = re.findall(rb"\((.*?)\) Tj", data)
        return "\n\n".join(line.decode("latin-1") for line in lines)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml = zf.read("word/document.xml").decode()
    return "\n\n".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", xml))


@pytest.fixture
def fake_converter(monkeypatch):
    monkeypatch.setattr(documents, "to_markdown", fake_to_markdown)


def long_document() -> documents.Document:
    sections = [f"## Section {i}\n\n" + f"Filler paragraph number {i} about weather and travel. " * 25
                for i in range(12)]
    sections.insert(7, "## Billing\n\nRefund policy: refunds are issued within 14 days, "
                       "to the original card.")
    return make_document("handbook.docx", "docx", "\n\n".join(sections), 50_000)


# ── Upload checks ────────────────────────────────────────────────────────────

def test_pdf_and_docx_are_accepted():
    assert documents.detect_kind("report.PDF", make_pdf(["hi"])) == "pdf"
    assert documents.detect_kind("notes.docx", make_docx(["hi"])) == "docx"


@pytest.mark.parametrize("name", ["notes.txt", "old.doc", "slides.pptx", "noextension"])
def test_other_file_types_are_rejected(name):
    with pytest.raises(DocumentError) as err:
        documents.detect_kind(name, b"%PDF-1.4 whatever")
    assert err.value.status == 415
    assert str(err.value) == "Only PDF and DOCX documents are supported."


def test_content_must_match_the_extension():
    with pytest.raises(DocumentError, match="not a valid PDF"):
        documents.detect_kind("fake.pdf", make_docx(["hi"]))
    with pytest.raises(DocumentError, match="not a valid DOCX"):
        documents.detect_kind("fake.docx", make_pdf(["hi"]))
    other_zip = io.BytesIO()
    with zipfile.ZipFile(other_zip, "w") as zf:
        zf.writestr("hello.txt", "not a word document")
    with pytest.raises(DocumentError, match="not a valid DOCX"):
        documents.detect_kind("archive.docx", other_zip.getvalue())


def test_size_limit_defaults_to_3_mb():
    assert config.DOCUMENT_MAX_MB == 3
    limit = documents.max_bytes()
    assert limit == 3 * 1024 * 1024
    at_limit = b"%PDF-1.4\n" + b"0" * (limit - 9)
    assert documents.detect_kind("big.pdf", at_limit) == "pdf"
    with pytest.raises(DocumentError) as err:
        documents.detect_kind("big.pdf", at_limit + b"0")
    assert err.value.status == 413 and str(err.value) == "The document is larger than 3 MB."


def test_empty_file_and_docx_zip_bomb_are_rejected(monkeypatch):
    with pytest.raises(DocumentError, match="empty"):
        documents.detect_kind("empty.pdf", b"")
    monkeypatch.setattr(documents, "MAX_UNZIPPED_BYTES", 100)
    with pytest.raises(DocumentError, match="too large once unpacked") as err:
        documents.detect_kind("bomb.docx", make_docx(["x" * 1000]))
    assert err.value.status == 413


def test_document_without_text_is_rejected(monkeypatch):
    monkeypatch.setattr(documents, "to_markdown", lambda data, kind: " \n\f\n ")
    with pytest.raises(DocumentError, match="No readable text"):
        load_document("scan.pdf", make_pdf(["ignored"]))


def test_converter_failure_becomes_a_readable_error(monkeypatch):
    def broken(data, kind):
        raise RuntimeError("corrupt xref")
    monkeypatch.setattr(documents, "to_markdown", broken)
    with pytest.raises(DocumentError, match=r"Couldn't read this PDF document \(RuntimeError\)"):
        load_document("bad.pdf", make_pdf(["x"]))


def test_loaded_document_keeps_the_base_name_and_speaks_its_title(fake_converter):
    doc = load_document("C:\\Users\\me\\quarterly_report-2026.pdf", make_pdf(CODENAME_LINES))
    assert doc.name == "quarterly_report-2026.pdf" and doc.kind == "pdf"
    assert "BLUEBIRD" in doc.markdown
    assert doc.ready_message == ("Your PDF document, quarterly report 2026, is ready. "
                                 "You can ask me anything about it.")
    assert doc.summary()["chars"] == len(doc.markdown)


# ── Excerpts (what read_document returns) ───────────────────────────────────

def test_short_document_is_returned_whole():
    doc = make_document("memo.docx", "docx", "# Memo\n\nLunch is at noon.", 100)
    text = excerpt(doc, "anything at all")
    assert text.endswith("# Memo\n\nLunch is at noon.") and "full text" in text


def test_long_document_returns_the_matching_passage_within_budget():
    doc = long_document()
    assert len(doc.markdown) > config.DOCUMENT_EXCERPT_CHARS
    text = excerpt(doc, "What is the refund policy?")
    assert "refunds are issued within 14 days" in text
    assert "## Billing" in text
    assert len(text) <= config.DOCUMENT_EXCERPT_CHARS + 200


def test_empty_or_unmatched_query_returns_the_beginning():
    doc = long_document()
    for query in ("", "quantum chromodynamics"):
        text = excerpt(doc, query)
        assert "here is the beginning" in text and "## Section 0" in text
        assert "Refund policy" not in text
    assert "nothing matched 'quantum chromodynamics'" in excerpt(doc, "quantum chromodynamics")


def test_chunks_carry_their_section_heading():
    doc = long_document()
    assert all(len(c) <= documents.CHUNK_CHARS + 40 for c in doc.chunks)
    assert all(c.startswith("## ") for c in doc.chunks)


# ── Tool and agent wiring ───────────────────────────────────────────────────

def test_read_document_tool_reads_the_attached_document():
    tool = make_read_document(long_document())
    assert tool.name == "read_document"
    assert "query" in tool.args
    assert "within 14 days" in tool.invoke({"query": "refund"})
    assert "## Section 0" in tool.invoke({})


def test_agent_gets_the_document_tool_only_while_a_document_is_attached():
    assert [t.name for t in agent_tools()] == ["web_search", "fetch_page"]
    doc = long_document()
    assert [t.name for t in agent_tools(doc)] == ["web_search", "fetch_page", "read_document"]


def test_prompt_mentions_the_document_but_keeps_the_conversation_open():
    plain = build_prompt("Be brief.", lite=True, today="2026-12-16")
    assert "read_document" not in plain and plain.endswith("Be brief.")
    with_doc = build_prompt("Be brief.", lite=True, today="2026-12-16", document=long_document())
    assert 'Word document, "handbook"' in with_doc and "read_document" in with_doc
    assert "can still ask about anything else" in with_doc
    assert "web_search" in with_doc  # web search stays available alongside the document


# ── Real conversion (MarkItDown) ─────────────────────────────────────────────

def test_real_pdf_converts_to_markdown():
    pytest.importorskip("markitdown")
    doc = load_document("status.pdf", make_pdf(CODENAME_LINES))
    assert "BLUEBIRD" in doc.markdown and "14 days" in doc.markdown


def test_real_docx_converts_to_markdown():
    pytest.importorskip("markitdown")
    doc = load_document("status.docx", make_docx(CODENAME_LINES))
    assert "BLUEBIRD" in doc.markdown and "14 days" in doc.markdown
