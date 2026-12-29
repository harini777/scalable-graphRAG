"""Normalize graph entity names and apply only explicitly approved aliases."""

from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from src.extract.relationships import RELATIONS

MERGE_FIELDS = ("entity_type", "from_key", "to_key", "from_name", "to_name", "reason", "approved")


def normalize_name(name: str) -> str:
    folded = unicodedata.normalize("NFKC", name).casefold()
    return " ".join(folded.replace("–", "-").replace("—", "-").split())


def collect_entities(rows: list[dict]) -> dict[tuple[str, str], set[str]]:
    entities = defaultdict(set)
    for row in rows:
        source_type, target_type = RELATIONS[row["kind"]]
        if source_type != "Paper":
            entities[source_type, normalize_name(row["source"])].add(row["source"])
        entities[target_type, normalize_name(row["target"])].add(row["target"])
    return dict(entities)


def _variants(name: str) -> set[str]:
    variants = [name, *re.findall(r"\(([^()]+)\)", name)]
    return {"".join(char for char in text if char.isalnum()) for text in variants} - {""}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with staged.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def safe_cell(text: str) -> str:
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def review_merges(entities: dict[tuple[str, str], set[str]], path: Path) -> dict[tuple[str, str], str]:
    def pair(row):
        return row["entity_type"], row["from_key"], row["to_key"]

    previous = {pair(row): row["approved"].strip().casefold() for row in read_csv(path)}
    suggestions = []
    raw_keys = {}
    for (kind, left), (other_kind, right) in combinations(sorted(entities), 2):
        if kind != other_kind or not (_variants(left) & _variants(right)):
            continue
        safe_pair = (kind, safe_cell(left), safe_cell(right))
        raw_keys[safe_pair] = (kind, left, right)
        suggestions.append({
            "entity_type": kind, "from_key": safe_pair[1], "to_key": safe_pair[2],
            "from_name": safe_cell(sorted(entities[kind, left])[0]),
            "to_name": safe_cell(sorted(entities[kind, right])[0]),
            "reason": "Matching name after removing punctuation, or matching parenthetical alias",
            "approved": previous.get(safe_pair, ""),
        })
    if any(row["approved"] not in ("", "yes", "no") for row in suggestions):
        raise ValueError("Merge approvals must be yes, no, or blank.")
    approved = {}
    for row in suggestions:
        if row["approved"] != "yes":
            continue
        kind, source, target = raw_keys[pair(row)]
        if (kind, source) in approved:
            raise ValueError(f"Choose only one approved target for {row['from_name']}.")
        approved[kind, source] = target
    for kind, source in approved:
        key = approved[kind, source]
        while (kind, key) in approved:
            key = approved[kind, key]
        approved[kind, source] = key
    write_csv(path, MERGE_FIELDS, suggestions)
    return approved
