import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.eval import baseline
from src.index import corpus_index
from src.llm import client
from src.models import AnswerResponse, Citation, RetrievalResult
from src.retrieve import full_text

QUESTIONS = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def make_question(question_id, *, verified, paper_ids):
    return baseline.BenchmarkQuestion(
        id=question_id,
        question=f"Question {question_id}?",
        reference_answer="Reference answer.",
        gold_paper_ids=paper_ids,
        type="single_paper" if len(paper_ids) == 1 else "multi_paper",
        verified=verified,
    )


def test_benchmark_contains_25_questions_of_each_type():
    questions, _ = baseline.load_questions(QUESTIONS)
    assert len(questions) == 50
    assert sum(item.type == "single_paper" for item in questions) == 25
    assert sum(item.type == "multi_paper" for item in questions) == 25
    for item in questions:
        assert {point.paper_id for point in item.evidence} == set(item.gold_paper_ids)


def test_empty_approval_fails_before_loading_retriever(monkeypatch):
    retriever = Mock(side_effect=AssertionError("Should stop before loading the model."))
    monkeypatch.setattr(corpus_index, "CorpusRetriever", retriever)
    item = make_question("q1", verified=False, paper_ids=["paper-a"])
    with pytest.raises(ValueError, match="No owner-verified questions"):
        baseline.run_baseline([item], "test-hash")
    retriever.assert_not_called()


def test_baseline_persists_verified_only_metrics_and_keeps_manual_score_empty(tmp_path, monkeypatch):
    verified = make_question("q1", verified=True, paper_ids=["paper-a", "paper-b"])
    draft = make_question("q2", verified=False, paper_ids=["paper-a"])
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(f"{verified.model_dump_json()}\n{draft.model_dump_json()}\n")
    index_path = tmp_path / "corpus.zip"
    index_path.write_bytes(b"fixture archive")
    monkeypatch.setattr(corpus_index, "CORPUS_INDEX_PATH", index_path)

    retriever = Mock()
    retriever.index.metadata = [{"paper_id": "paper-a"}, {"paper_id": "paper-b"}]
    retriever.embedder.model_name = "fixture-embedding"
    retriever.embedder.device = "cpu"
    monkeypatch.setattr(corpus_index, "CorpusRetriever", Mock(return_value=retriever))

    llm = Mock(provider="fixture-provider", model="fixture-model")
    monkeypatch.setattr(client, "LLMClient", Mock(return_value=llm))

    hit = RetrievalResult(
        chunk_id="chunk-a", paper_id="paper-a", text="Evidence.", score=0.9,
        metadata={"title": "Paper A", "page": 2, "url": "https://arxiv.org/abs/1234.1234v1"},
    )
    pipeline = Mock()
    pipeline.query.return_value = AnswerResponse(
        query=verified.question,
        answer="A supported claim. [1] [9]",
        system_name="Plain RAG",
        citations=[
            Citation(
                number=1, chunk_id=hit.chunk_id, paper_id=hit.paper_id,
                paper_title=hit.metadata["title"], supporting_text=hit.text,
                page=hit.metadata["page"], url=hit.metadata["url"],
            )
        ],
        retrieved_results=[hit],
        retrieved_paper_ids=["paper-a", "paper-a", "paper-b"],
        latency_ms=350,
        total_tokens=80,
        context_tokens=70,
    )
    monkeypatch.setattr(full_text, "CorpusRAGPipeline", Mock(return_value=pipeline))

    output = tmp_path / "baseline.json"
    monkeypatch.setattr("sys.argv", [
        "baseline", "--questions", str(questions_path), "--output", str(output),
    ])
    baseline.main()
    payload = json.loads(output.read_text())
    pipeline.query.assert_called_once_with(verified.question, use_cache=False)
    assert payload["unverified_questions_skipped"] == 1
    assert payload["settings"]["llm_model"] == "fixture-model"
    assert payload["settings"]["index_sha256"]
    row, = payload["results"]
    assert row["recall_at_8"] == 1
    assert row["evidence_chunk_ids"] == ["chunk-a"]
    assert row["citation_validity"] == 0.5
    assert row["manual_answer_score"] is None
    assert payload["summary"]["overall"]["mean_manual_answer_score"] is None

    checkpoint = tmp_path / "interrupted.json"
    checkpoint.write_text(json.dumps({
        "started_at": payload["started_at"],
        "settings": payload["settings"],
        "results": payload["results"],
    }))
    questions, digest = baseline.load_questions(questions_path)
    resumed = baseline.run_baseline(questions, digest, checkpoint)
    assert resumed == payload
    pipeline.query.assert_called_once()

    row["manual_answer_score"] = 2
    assert baseline.summaries([row])["multi_paper"]["mean_manual_answer_score"] == 2


def test_citation_validity_is_unavailable_when_there_are_no_citations():
    response = AnswerResponse(
        query="Why?", answer="Not found in these papers", system_name="Plain RAG", latency_ms=1,
    )
    question = make_question("q1", verified=True, paper_ids=["paper-a"])
    row = baseline.score_question(question, response, corpus_index.CORPUS_TOP_K)
    assert row["citation_validity"] is None
    assert baseline.summarize([row])["answers_without_citations"] == 1
