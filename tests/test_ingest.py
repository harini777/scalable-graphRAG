from contextlib import closing
import re
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import pymupdf

from src.ingest import corpus
from src.ingest.pdf import MAX_TOKENS, extract_chunks


class WordTokenizer:
    """A local tokenizer fixture with one token per word and two special tokens."""

    is_fast = True

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [match.span() for match in re.finditer(r"\S+", text)]}

    def encode(self, text, **kwargs):
        return [None] * (len(text.split()) + 2)


def _make_paper(path):
    with pymupdf.open() as document:
        for number in range(1, 4):
            page = document.new_page()
            page.insert_text((55, 40), "Repeated running header")
            page.insert_text((285, 820), str(number))
            if number == 1:
                page.insert_text((55, 120), "1", fontname="hebo", fontsize=14)
                page.insert_text((85, 120), "Introduction", fontname="hebo", fontsize=14)
                for line in range(45):
                    page.insert_text(
                        (55, 150 + 13 * line),
                        " ".join(f"w{line * 12 + index}" for index in range(12)),
                    )
            elif number == 2:
                page.insert_text((55, 120), "References", fontname="hebo", fontsize=14)
                page.insert_text((55, 150), "This reference entry should be removed.")
            else:
                page.insert_text((55, 120), "Appendix A", fontname="hebo", fontsize=14)
                page.insert_text((55, 150), "This appendix includes useful evidence.")
        document.save(path)


def test_extract_chunks_retains_page_and_section_and_drops_references(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _make_paper(pdf)
    chunks = list(extract_chunks(pdf, WordTokenizer()))
    assert [(chunk.page, chunk.section) for chunk in chunks] == [
        (1, "1 Introduction"), (1, "1 Introduction"), (3, "Appendix A"),
    ]
    assert chunks[0].token_count == 402
    assert chunks[0].text.split()[-60:] == chunks[1].text.split()[:60]
    assert all(chunk.token_count <= MAX_TOKENS for chunk in chunks)
    assert all("running header" not in chunk.text and "reference entry" not in chunk.text for chunk in chunks)
    assert "useful evidence" in chunks[-1].text


def test_arxiv_entry_keeps_version_and_metadata():
    entry = ET.fromstring("""<entry xmlns="http://www.w3.org/2005/Atom">
        <id>http://arxiv.org/abs/2106.09685v2</id>
        <title>Low-Rank Adaptation</title>
        <published>2021-06-17T14:29:40Z</published>
        <author><name>Example Author</name></author>
    </entry>""")
    paper = corpus._parse_entry(entry)
    assert paper == corpus.ArxivPaper(
        "2106.09685", 2, "Low-Rank Adaptation", ("Example Author",),
        "2021-06-17T14:29:40Z", "https://arxiv.org/abs/2106.09685v2",
    )


def test_ingestion_skips_failed_paper_and_resumes(tmp_path, monkeypatch, caplog):
    failed = corpus.ArxivPaper("2106.09685", 1, "Bad PDF", ("Test Author",), "2021-01-01", "url")
    good = corpus.ArxivPaper("2305.14314", 1, "Good PDF", ("Test Author",), "2023-01-01", "url")

    def download(self, paper, path):
        if paper == failed:
            raise OSError("download failed")
        _make_paper(path)

    monkeypatch.setattr(corpus.ArxivClient, "search", lambda self, limit: iter((failed, good)))
    monkeypatch.setattr(corpus.ArxivClient, "download", download)
    assert corpus.ingest_papers(tmp_path, 1, "test", WordTokenizer()) == 1
    assert "Skipping 2106.09685v1" in caplog.text

    search = Mock(side_effect=AssertionError("no network on a complete rerun"))
    monkeypatch.setattr(corpus.ArxivClient, "search", search)
    assert corpus.ingest_papers(tmp_path, 1, "test", WordTokenizer()) == 1
    search.assert_not_called()

    with closing(corpus.open_corpus(tmp_path / "corpus.sqlite3")) as database:
        assert database.execute("SELECT paper_id FROM papers").fetchall() == [(good.paper_id,)]
        assert database.execute("SELECT DISTINCT page FROM chunks ORDER BY page").fetchall() == [(1,), (3,)]
        assert database.execute("PRAGMA foreign_key_check").fetchall() == []


def test_arxiv_requests_are_paced(monkeypatch):
    session = Mock()
    session.headers = {}
    session.get.return_value.status_code = 200
    monkeypatch.setattr(corpus.time, "monotonic", Mock(side_effect=[5.0, 6.0, 8.05]))
    sleep = Mock()
    monkeypatch.setattr(corpus.time, "sleep", sleep)

    client = corpus.ArxivClient(session)
    client.get("https://export.arxiv.org/api/query")
    client.get("https://arxiv.org/pdf/2106.09685v2")

    assert session.headers["User-Agent"] == corpus.USER_AGENT
    sleep.assert_called_once_with(3.05 - 1.0)
