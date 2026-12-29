import pytest

from src.extract import relationships
from src.extract.relationships import Passage, Proposals, select_passages, validate_evidence
from src.graph.snapshot import build_snapshot, report_precision, review_sample, SAMPLE_FIELDS
from src.resolve.entities import collect_entities, read_csv, review_merges, write_csv


def test_extraction_rejects_fabricated_quotes_and_other_chunks():
    source = Passage("p1_c1", "p1", 2, "Method", "We introduce\nLoRA for adapting models.")
    items = [
        {"kind": "PROPOSES", "source": "", "target": "LoRA",
         "chunk_id": source.chunk_id, "quote": "We introduce LoRA for adapting models."},
        {"kind": "PROPOSES", "source": "", "target": "Other",
         "chunk_id": "p1_c7", "quote": "We introduce LoRA for adapting models."},
        {"kind": "USES", "source": "", "target": "GLUE",
         "chunk_id": source.chunk_id, "quote": "We use the GLUE benchmark."},
        {"kind": "ADDRESSES", "source": "", "target": "adaptation",
         "chunk_id": source.chunk_id, "quote": "We introduce LoRA for adapting models."},
    ]
    valid = validate_evidence(Proposals.model_validate({"relationships": items}), [source])
    assert len(valid) == 1
    assert valid[0]["quote"] == source.text
    assert valid[0]["paper_id"] == "p1"
    assert valid[0]["page"] == 2


def test_checkpoint_reuses_accepted_rows_without_calling_model(tmp_path, monkeypatch):
    abstract = Passage("p1_c0", "p1", 1, "Abstract", "We propose Ada for efficient adaptation.")
    methods = Passage("p1_c1", "p1", 2, "4 Method", "Method. " + "Details of adaptation. " * 20)
    comments = Passage("p1_c2", "p1", 3, "Related work", "Earlier work. " * 25)
    experimental = Passage("p1_c3", "p1", 4, "5 Experiments", "Experiments. " + "Details of evaluation. " * 20)
    papers = [{"paper_id": "p1", "title": "Example"}]
    passages = {"p1": [abstract, methods, comments, experimental]}
    assert select_passages(passages["p1"]) == [abstract, methods, experimental]

    class FakeClient:
        provider = "mock"
        model = "fixture"
        calls = 0

        def complete(self, system, user, *, json_object, validate):
            assert json_object
            FakeClient.calls += 1
            reply = (
                '{"relationships":[{"kind":"PROPOSES","source":"","target":"Ada",'
                '"chunk_id":"p1_c0","quote":"We propose Ada for efficient adaptation."}]}'
            )
            validate(reply)
            return {"text": reply}

    monkeypatch.setattr(relationships, "LLMClient", FakeClient)
    path = tmp_path / "checkpoint.sqlite3"
    assert relationships.extract_all(papers, passages, path) == relationships.extract_all(papers, passages, path)
    assert FakeClient.calls == 1


def edge(target, *, chunk="p1_c1"):
    return {
        "kind": "PROPOSES", "source": "", "target": target, "paper_id": "p1",
        "chunk_id": chunk, "page": 1, "quote": "The paper proposes a method.",
    }


PAPERS = [{"paper_id": "p1", "title": "Paper title", "url": "https://arxiv.org/abs/p1v1"}]


def test_matching_merges_only_after_explicit_approval(tmp_path):
    rows = [edge("Fast-LoRA"), edge("FAST-LoRA"), edge("Fast LoRA", chunk="p1_c2")]
    entities = collect_entities(rows)
    path = tmp_path / "merge_suggestions.csv"
    assert not review_merges(entities, path)
    assert len(build_snapshot(PAPERS, rows, {})["relationships"]) == 2
    suggestion, = read_csv(path)
    suggestion["approved"] = "yes"
    write_csv(path, tuple(suggestion), [suggestion])
    approved = review_merges(entities, path)
    snapshot = build_snapshot(PAPERS, rows, approved)
    assert len(snapshot["relationships"]) == 1
    assert len(snapshot["nodes"]["Method"]) == 1
    assert set(snapshot["nodes"]["Method"][0]["aliases"]) == {"Fast-LoRA", "FAST-LoRA", "Fast LoRA"}


def test_precision_requires_fifty_owner_labels_and_preserves_sample(tmp_path):
    snapshot = build_snapshot(PAPERS, [edge(f"Method {i}") for i in range(100)], {})
    path = tmp_path / "graph_review.csv"
    review_sample(snapshot, path)
    with pytest.raises(ValueError, match="Owner review still needed for 50"):
        report_precision(snapshot, path)
    sample = read_csv(path)
    assert len(sample) == 50
    for index, row in enumerate(sample):
        row["correct"] = "yes" if index < 42 else "no"
    write_csv(path, SAMPLE_FIELDS, list(reversed(sample)))
    assert report_precision(snapshot, path)["precision"] == 0.84
    review_sample(snapshot, path)
    assert report_precision(snapshot, path)["meets_threshold"]
