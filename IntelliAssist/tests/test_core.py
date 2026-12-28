import io
import sys
from pathlib import Path

from docx import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "sample_docs" / "college_library.txt"


def make_index():
    docs = core.load_file(SAMPLE.name, SAMPLE.read_bytes())
    return core.Index(core.split(docs), DeterministicFakeEmbedding(size=64))


def test_docx_text_and_tables():
    d = Document()
    d.add_paragraph("Hello")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "a", "b"
    buf = io.BytesIO()
    d.save(buf)
    assert core.load_file("x.docx", buf.getvalue())[0].page_content == "Hello\na | b"


def test_keyword_search():
    hits = make_index().search("fine for late return", "Keyword (TF-IDF)")
    assert "fine" in hits[0].page_content.lower()


def test_no_keyword_match():
    llm = FakeListChatModel(responses=["unused"])
    reply, hits = core.answer(llm, make_index(), "zzzz", method="Keyword (TF-IDF)")
    assert hits == [] and "couldn't find" in reply


def test_answer_returns_sources():
    llm = FakeListChatModel(responses=["14 days [1]"])
    reply, hits = core.answer(llm, make_index(), "How long can I keep a book?")
    assert reply == "14 days [1]" and hits


def test_handbook_docx_keyword_search():
    path = SAMPLE.with_name("library_handbook.docx")
    chunks = core.split(core.load_file(path.name, path.read_bytes()))
    index = core.Index(chunks, DeterministicFakeEmbedding(size=64))
    hits = index.search("How much does printing a colour page cost?", "Keyword (TF-IDF)")
    assert len(chunks) > 4 and "Rs. 10 per colour page" in hits[0].page_content
