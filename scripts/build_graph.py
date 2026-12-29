import argparse
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.extract.relationships import extract_all, read_corpus
from src.graph.snapshot import build_snapshot, report_precision, review_sample
from src.resolve.entities import collect_entities, review_merges


def write_json(path: Path, data: dict) -> None:
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare, load, or review the paper knowledge graph.")
    parser.add_argument("action", choices=("prepare", "load", "precision"))
    args = parser.parse_args()

    data = settings.DATA_DIR
    snapshot_path = data / "graph_snapshot.json"
    review_path = data / "graph_review.csv"
    try:
        if args.action == "prepare":
            papers, passages = read_corpus(data / "corpus.sqlite3")
            rows = extract_all(papers, passages, data / "graph_extractions.sqlite3")
            approved = review_merges(collect_entities(rows), data / "merge_suggestions.csv")
            snapshot = build_snapshot(papers, rows, approved)
            write_json(snapshot_path, snapshot)
            review_sample(snapshot, review_path)
            print(f"Prepared {len(papers)} papers and {len(snapshot['relationships'])} relationships.")
            return

        if not snapshot_path.is_file():
            raise FileNotFoundError("Prepare the graph first with python scripts/build_graph.py prepare.")
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if args.action == "load":
            from src.graph.neo4j_store import load_snapshot

            print(json.dumps(load_snapshot(snapshot), indent=2))
        else:
            report = report_precision(snapshot, review_path)
            path = data / "graph_precision.json"
            write_json(path, report)
            print(f"Owner-reviewed precision: {report['correct']}/{report['sample_size']} "
                  f"({report['precision']:.0%}). Saved to {path}")
            if not report["meets_threshold"]:
                parser.exit(1, "Precision is below 80%. Improve extraction and repeat review.\n")
    except (KeyError, OSError, RuntimeError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
