import argparse
from contextlib import closing
import logging
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.ingest.corpus import ingest_papers


def print_samples(database_path: Path, paper_ids: list[str]) -> None:
    with closing(sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        papers = db.execute("SELECT paper_id, title, url FROM papers ORDER BY paper_id").fetchall()
        if not papers:
            raise ValueError("No papers in the corpus. Run ingestion first.")
        by_id = {paper[0]: paper for paper in papers}
        unknown = [paper_id for paper_id in paper_ids if paper_id not in by_id]
        if unknown:
            raise ValueError(f"Paper IDs unavailable in the corpus: {', '.join(unknown)}")
        samples = [by_id[paper_id] for paper_id in paper_ids] if paper_ids else papers[:3]
        for paper_id, title, url in samples:
            print(f"\n{paper_id}  {title}\n{url}")
            for page, section, token_count, text in db.execute(
                """SELECT page, section, token_count, text FROM chunks
                   WHERE paper_id = ?
                   ORDER BY CASE WHEN page > 1 THEN 0 ELSE 1 END,
                            CASE WHEN length(text) >= 600 THEN 0 ELSE 1 END, chunk_index
                   LIMIT 1""",
                (paper_id,),
            ):
                print(f"Page {page} | {section} | {token_count} tokens\n{text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest full-text arXiv papers about LLM adaptation.")
    parser.add_argument("--limit", type=int, default=20, help="Target number of papers in SQLite")
    parser.add_argument("--samples", action="store_true", help="Print samples from SQLite without downloading")
    parser.add_argument("--paper-id", action="append", default=[], help="Paper ID to preview (repeatable)")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.paper_id and not args.samples:
        parser.error("--paper-id requires --samples")

    database_path = settings.DATA_DIR / "corpus.sqlite3"
    try:
        if args.samples:
            print_samples(database_path, args.paper_id)
            return

        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        log_path = settings.DATA_DIR / "ingest.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        )
        count = ingest_papers(settings.DATA_DIR, args.limit, settings.EMBEDDING_MODEL)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Ingestion error: {error}\n")
    print(f"{count} papers stored in {database_path}")
    if count < args.limit:
        parser.exit(1, f"Target was {args.limit} papers. See {log_path} for failures.\n")


if __name__ == "__main__":
    main()
