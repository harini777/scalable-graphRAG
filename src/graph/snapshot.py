"""Prepare the graph snapshot and manage its owner-reviewed precision sample."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import json
import random

from src.extract.relationships import RELATIONS
from src.resolve.entities import collect_entities, normalize_name, read_csv, safe_cell, write_csv

OWNER = "scalable-graphRAG"
SAMPLE_SIZE = 50
SAMPLE_SEED = 42
SAMPLE_FIELDS = (
    "relationship_id", "kind", "source", "target", "paper_id", "chunk_id",
    "page", "pdf_url", "quote", "correct", "notes",
)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build_snapshot(papers: list[dict], rows: list[dict], approved: dict[tuple[str, str], str]) -> dict:
    def key(kind, value):
        return f"{OWNER}:{kind}:{value}"

    names = collect_entities(rows)
    nodes = {kind: [] for kind in ("Paper", "Method", "Dataset", "Task")}
    paper_by_id = {paper["paper_id"]: paper for paper in papers}
    for paper_id, paper in sorted(paper_by_id.items()):
        nodes["Paper"].append({"key": key("Paper", paper_id), **paper})

    aliases = defaultdict(set)
    for (kind, name_key), spellings in sorted(names.items()):
        canonical = approved.get((kind, name_key), name_key)
        aliases[kind, canonical].update(spellings)
    for (kind, canonical), spellings in sorted(aliases.items()):
        nodes[kind].append({
            "key": key(kind, canonical), "normalized_name": canonical,
            "name": sorted(names[kind, canonical])[0], "aliases": sorted(spellings),
        })

    relationships = {}
    for row in rows:
        kind = row["kind"]
        source_type, target_type = RELATIONS[kind]
        target = normalize_name(row["target"])
        target = approved.get((target_type, target), target)
        paper_id = row["paper_id"]
        if source_type == "Paper":
            source = paper_id
            source_name = paper_by_id[paper_id]["title"]
        else:
            source = normalize_name(row["source"])
            source = approved.get((source_type, source), source)
            source_name = sorted(names[source_type, source])[0]
        if (source_type, source) == (target_type, target):
            continue
        source_key, target_key = key(source_type, source), key(target_type, target)
        relation_key = f"{OWNER}:{digest([kind, source_key, target_key, paper_id])}"
        existing = relationships.get(relation_key)
        if existing and len(existing["quote"]) >= len(row["quote"]):
            continue
        relationships[relation_key] = {
            "relationship_id": relation_key, "kind": kind, "source_key": source_key,
            "target_key": target_key, "source": source_name, "target": sorted(names[target_type, target])[0],
            "paper_id": paper_id, "chunk_id": row["chunk_id"], "page": row["page"], "quote": row["quote"],
            "pdf_url": paper_by_id[paper_id]["url"].replace("/abs/", "/pdf/") + f"#page={row['page']}",
        }
    return {"nodes": nodes, "relationships": [relationships[key] for key in sorted(relationships)]}


def review_sample(snapshot: dict, path: Path) -> None:
    existing = {row["relationship_id"]: row for row in read_csv(path)}
    candidates = snapshot["relationships"]
    chosen = random.Random(SAMPLE_SEED).sample(candidates, min(SAMPLE_SIZE, len(candidates)))
    review = []
    for item in chosen:
        row = {field: item[field] for field in SAMPLE_FIELDS[:-2]}
        for field in ("source", "target", "quote"):
            row[field] = safe_cell(row[field])
        prior = existing.get(row["relationship_id"])
        unchanged = prior and all(prior[field] == str(value) for field, value in row.items())
        row["correct"] = prior["correct"] if unchanged else ""
        row["notes"] = prior["notes"] if unchanged else ""
        review.append(row)
    write_csv(path, SAMPLE_FIELDS, review)


def report_precision(snapshot: dict, sample_path: Path) -> dict:
    sample = read_csv(sample_path)
    candidates = snapshot["relationships"]
    if len(candidates) < SAMPLE_SIZE:
        raise ValueError(f"Precision requires at least {SAMPLE_SIZE} extracted relationships. Found {len(candidates)}.")
    expected = random.Random(SAMPLE_SEED).sample(candidates, SAMPLE_SIZE)
    by_id = {row["relationship_id"]: row for row in sample}
    if len(sample) != SAMPLE_SIZE or by_id.keys() != {row["relationship_id"] for row in expected}:
        raise ValueError("The review sample changed. Regenerate it with the prepare command.")
    for item in expected:
        reviewed = by_id[item["relationship_id"]]
        for field in SAMPLE_FIELDS[:-2]:
            expected_value = safe_cell(item[field]) if field in ("source", "target", "quote") else str(item[field])
            if reviewed[field] != expected_value:
                raise ValueError("The review evidence changed. Regenerate the sample with the prepare command.")
    decisions = [row["correct"].strip().casefold() for row in sample]
    if set(decisions) - {"yes", "no"}:
        raise ValueError(f"Owner review still needed for {sum(mark not in ('yes', 'no') for mark in decisions)} relationships.")
    correct = decisions.count("yes")
    return {
        "correct": correct, "sample_size": SAMPLE_SIZE, "precision": correct / SAMPLE_SIZE,
        "threshold": 0.8, "meets_threshold": correct / SAMPLE_SIZE >= 0.8,
        "sample_seed": SAMPLE_SEED, "snapshot_sha256": digest(snapshot),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
