"""Collect versioned arXiv PDFs and atomically store their chunks in SQLite."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
import time
from typing import Iterator
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

import pymupdf
import requests
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.ingest.arxiv import ARXIV_API_BASE, ATOM_NS, clean_text
from src.ingest.pdf import PDFChunk, extract_chunks

logger = logging.getLogger(__name__)

USER_AGENT = "scalable-graphRAG/1.0 (research paper corpus; LLM adaptation and efficiency)"
ANCHOR_IDS = "2106.09685,2305.14314,2309.12307"
TOPIC_QUERY = (
    '(cat:cs.CL OR cat:cs.LG OR cat:cs.AI) AND '
    '(ti:LoRA OR ti:QLoRA OR ti:LongLoRA OR ti:"parameter-efficient fine-tuning") AND '
    '(abs:"language model" OR abs:"language models" OR abs:LLM OR abs:LLMs)'
)
ARXIV_ID = re.compile(r"(?P<id>\d{4}\.\d{4,5}|[a-zA-Z][a-zA-Z.-]*/\d{7})v(?P<version>[1-9]\d*)")


@dataclass(frozen=True)
class ArxivPaper:
    paper_id: str
    version: int
    title: str
    authors: tuple[str, ...]
    published: str
    url: str

    @property
    def versioned_id(self) -> str:
        return f"{self.paper_id}v{self.version}"


class ArxivClient:
    def __init__(self, session: requests.Session):
        self.session = session
        self.session.headers["User-Agent"] = USER_AGENT
        self.last_request = None

    def get(self, url: str, **kwargs) -> requests.Response:
        for attempt in range(3):
            if self.last_request is not None:
                time.sleep(max(0, 3.05 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            reply = self.session.get(url, timeout=(10, 60), allow_redirects=False, **kwargs)
            if reply.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                if 300 <= reply.status_code < 400:
                    reply.close()
                    raise requests.HTTPError(f"Unexpected redirect from {url}")
                try:
                    reply.raise_for_status()
                except requests.HTTPError:
                    reply.close()
                    raise
                return reply
            retry_after = reply.headers.get("Retry-After", "")
            reply.close()
            if retry_after.isdecimal():
                time.sleep(int(retry_after))
        raise AssertionError("unreachable")

    def search(self, limit: int) -> Iterator[ArxivPaper]:
        # Start with the original LoRA, QLoRA and LongLoRA papers, then expand by title.
        seen = set()
        queries = [
            {"id_list": ANCHOR_IDS, "max_results": 3},
            {
                "search_query": TOPIC_QUERY,
                "sortBy": "relevance",
                "start": 0,
                "max_results": min(100, max(40, limit * 2)),
            },
        ]
        for params in queries:
            while True:
                try:
                    with self.get(ARXIV_API_BASE, params=params) as response:
                        entries = ET.fromstring(response.content).findall("atom:entry", ATOM_NS)
                except (requests.RequestException, ET.ParseError) as error:
                    logger.error("arXiv search failed: %s", error)
                    break
                for entry in entries:
                    try:
                        paper = _parse_entry(entry)
                    except ValueError as error:
                        logger.warning("Skipping arXiv entry: %s", error)
                        continue
                    if paper.paper_id not in seen:
                        seen.add(paper.paper_id)
                        yield paper
                if "start" not in params or len(entries) < params["max_results"]:
                    break
                params["start"] += len(entries)

    def download(self, paper: ArxivPaper, destination: Path) -> None:
        if destination.is_file():
            return
        with self.get(f"https://arxiv.org/pdf/{paper.versioned_id}", stream=True) as response:
            temporary_path = None
            try:
                with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
                    temporary_path = Path(output.name)
                    for block in response.iter_content(chunk_size=65536):
                        output.write(block)
                with pymupdf.open(temporary_path) as document:
                    if not document.is_pdf or not document.page_count or document.is_repaired:
                        raise ValueError("arXiv returned an invalid or incomplete PDF")
                temporary_path.replace(destination)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)


def _parse_entry(entry: ET.Element) -> ArxivPaper:
    source = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
    url = urlsplit(source)
    match = ARXIV_ID.fullmatch(url.path.removeprefix("/abs/"))
    if url.hostname not in ("arxiv.org", "www.arxiv.org") or not match:
        raise ValueError(f"missing or invalid versioned arXiv ID ({source})")
    title = clean_text(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
    published = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()
    authors = tuple(
        name for author in entry.findall("atom:author", ATOM_NS)
        if (name := clean_text(author.findtext("atom:name", default="", namespaces=ATOM_NS)))
    )
    if not title or not authors:
        raise ValueError(f"missing title or authors for {match[0]}")
    try:
        datetime.fromisoformat(published)
    except ValueError:
        raise ValueError(f"missing or invalid publication date for {match[0]}") from None
    return ArxivPaper(match["id"], int(match["version"]), title, authors, published,
                      f"https://arxiv.org/abs/{match[0]}")


def open_corpus(path: Path) -> sqlite3.Connection:
    database = sqlite3.connect(path)
    try:
        database.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                version INTEGER NOT NULL,
                title TEXT NOT NULL,
                authors TEXT NOT NULL,
                published TEXT NOT NULL,
                url TEXT NOT NULL,
                pdf_path TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                page INTEGER NOT NULL CHECK (page >= 1),
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                token_count INTEGER NOT NULL CHECK (token_count BETWEEN 1 AND 512),
                UNIQUE (paper_id, chunk_index)
            );
        """)
    except sqlite3.Error:
        database.close()
        raise
    return database


def _store_paper(
    database: sqlite3.Connection, paper: ArxivPaper, pdf_path: Path, chunks: list[PDFChunk]
) -> None:
    with database:
        added = database.execute(
            """INSERT INTO papers (paper_id, version, title, authors, published, url, pdf_path)
               VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (paper_id) DO NOTHING""",
            (paper.paper_id, paper.version, paper.title, json.dumps(paper.authors, ensure_ascii=False),
             paper.published, paper.url, pdf_path.as_posix()),
        ).rowcount
        if added:
            database.executemany(
                """INSERT INTO chunks (chunk_id, paper_id, chunk_index, page, section, text, token_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ((f"{paper.versioned_id}_c{i}", paper.paper_id, i, chunk.page, chunk.section,
                  chunk.text, chunk.token_count) for i, chunk in enumerate(chunks)),
            )


def ingest_papers(
    data_dir: Path, limit: int, embedding_model: str, tokenizer: PreTrainedTokenizerBase | None = None
) -> int:
    pdf_dir = data_dir / "raw" / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    with closing(open_corpus(data_dir / "corpus.sqlite3")) as database, requests.Session() as session:
        stored = {row[0] for row in database.execute("SELECT paper_id FROM papers")}
        if len(stored) >= limit:
            return len(stored)

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(embedding_model, use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError("The embedding model needs a fast tokenizer with character offsets.")

        client = ArxivClient(session)
        for paper in client.search(limit):
            if paper.paper_id in stored:
                continue
            pdf_path = pdf_dir / f"{paper.versioned_id.replace('/', '_')}.pdf"
            try:
                client.download(paper, pdf_path)
                chunks = list(extract_chunks(pdf_path, tokenizer))
                if not chunks:
                    raise ValueError("PDF has no extractable text")
                _store_paper(database, paper, pdf_path.relative_to(data_dir), chunks)
            except (OSError, ValueError, RuntimeError, requests.RequestException) as error:
                logger.error("Skipping %s (%s): %s", paper.versioned_id, paper.title, error)
                continue

            stored.add(paper.paper_id)
            logger.info("Stored %s with %d chunks (%d/%d papers)",
                        paper.versioned_id, len(chunks), len(stored), limit)
            if len(stored) >= limit:
                break
        return len(stored)
