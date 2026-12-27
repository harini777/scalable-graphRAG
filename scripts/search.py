import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.index.corpus_index import search_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the eight most similar full-text paper chunks.")
    parser.add_argument("question", help="Question to search for")
    args = parser.parse_args()

    try:
        results = search_corpus(args.question)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Search failed: {error}\n")

    for rank, hit in enumerate(results, start=1):
        meta = hit.metadata
        print(f"{rank}. {meta['title']} | similarity {hit.score:.4f}")
        print(f"   Page {meta['page']} | {meta['section']} | {hit.chunk_id}")
        print(f"   {meta['url']}")
        print(f"{hit.text}\n")


if __name__ == "__main__":
    main()
