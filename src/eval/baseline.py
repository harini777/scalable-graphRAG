"""Evaluate full-text Plain RAG on owner-verified benchmark questions."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import settings
from src.eval.metrics import compute_system_metrics, recall_at_k
from src.models import AnswerResponse


class EvidenceLocation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    paper_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    url: str = Field(min_length=1)


class BenchmarkQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    gold_paper_ids: list[str] = Field(min_length=1)
    type: Literal["single_paper", "multi_paper"]
    verified: bool
    evidence: list[EvidenceLocation] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_gold_papers(self):
        distinct = set(self.gold_paper_ids)
        if "" in distinct or len(distinct) != len(self.gold_paper_ids):
            raise ValueError("Gold paper IDs must be distinct and nonempty.")
        if (len(distinct) == 1) != (self.type == "single_paper"):
            raise ValueError("Single-paper questions need one gold paper; multi-paper questions need at least two.")
        if self.evidence and {item.paper_id for item in self.evidence} != distinct:
            raise ValueError("Evidence locations must cover exactly the gold papers.")
        return self


def load_questions(path: Path) -> tuple[list[BenchmarkQuestion], str]:
    data = path.read_bytes()
    questions = []
    ids = set()
    texts = set()
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            question = BenchmarkQuestion.model_validate_json(line)
            text = " ".join(question.question.casefold().split())
            if question.id in ids or text in texts:
                raise ValueError("Question IDs and question text must be unique.")
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from None
        questions.append(question)
        ids.add(question.id)
        texts.add(text)
    if not questions:
        raise ValueError(f"No benchmark questions found in {path}.")
    return questions, hashlib.sha256(data).hexdigest()


def print_review(questions: list[BenchmarkQuestion]) -> None:
    print("# Phase 4 benchmark review\n")
    print("Check the question and candidate answer against each linked PDF page. "
          "Correct any errors in eval/questions.jsonl and set verified to true for items you approve.\n")
    for question in questions:
        print(f"## {question.id} · {question.type.replace('_', '-')}\n")
        print(question.question, end="\n\n")
        print(f"Candidate answer — {question.reference_answer}\n")
        if question.verified:
            print("Owner verified.\n")
        for source in question.evidence:
            print(f"- [{source.paper_id}, PDF p. {source.page}]({source.url}) · `{source.chunk_id}`")
        print()


def citation_counts(response: AnswerResponse) -> tuple[int, int]:
    references = [int(number) for number in re.findall(r"\[([0-9]+)\]", response.answer)]
    citations = {citation.number: citation for citation in response.citations}

    def resolves(number: int) -> bool:
        citation = citations.get(number)
        if citation is None or not 1 <= number <= len(response.retrieved_results):
            return False
        chunk = response.retrieved_results[number - 1]
        return (
            citation.chunk_id == chunk.chunk_id
            and citation.paper_id == chunk.paper_id
            and citation.paper_title == chunk.metadata.get("title")
            and citation.page == chunk.metadata.get("page")
            and citation.url == chunk.metadata.get("url")
        )

    return sum(resolves(number) for number in references), len(references)


def score_question(question: BenchmarkQuestion, response: AnswerResponse, top_k: int) -> dict:
    valid, total = citation_counts(response)
    return {
        "id": question.id,
        "type": question.type,
        "question": question.question,
        "reference_answer": question.reference_answer,
        "gold_paper_ids": question.gold_paper_ids,
        "retrieved_paper_ids": response.retrieved_paper_ids,
        "evidence_chunk_ids": [chunk.chunk_id for chunk in response.retrieved_results],
        "answer": response.answer,
        "citations": [citation.model_dump() for citation in response.citations],
        "recall_at_8": recall_at_k(question.gold_paper_ids, response.retrieved_paper_ids, top_k),
        "valid_citations": valid,
        "total_citations": total,
        "citation_validity": valid / total if total else None,
        "latency_ms": response.latency_ms,
        "llm_tokens": response.total_tokens,
        "context_tokens": response.context_tokens,
        "manual_answer_score": None,
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"questions": 0}

    valid = sum(row["valid_citations"] for row in rows)
    total = sum(row["total_citations"] for row in rows)
    scores = [row["manual_answer_score"] for row in rows if row["manual_answer_score"] is not None]
    if any(type(score) is not int or score not in (0, 1, 2) for score in scores):
        raise ValueError("Manual answer scores must be 0, 1, 2, or null.")
    return {
        "questions": len(rows),
        "mean_recall_at_8": mean(row["recall_at_8"] for row in rows),
        "citation_validity": valid / total if total else None,
        "valid_citations": valid,
        "total_citations": total,
        "answers_without_citations": sum(row["total_citations"] == 0 for row in rows),
        "latency": compute_system_metrics([row["latency_ms"] for row in rows]),
        "total_llm_tokens": sum(row["llm_tokens"] for row in rows),
        "mean_llm_tokens": mean(row["llm_tokens"] for row in rows),
        "manually_scored_questions": len(scores),
        "mean_manual_answer_score": mean(scores) if scores else None,
    }


def summaries(rows: list[dict]) -> dict:
    return {
        "overall": summarize(rows),
        "single_paper": summarize([row for row in rows if row["type"] == "single_paper"]),
        "multi_paper": summarize([row for row in rows if row["type"] == "multi_paper"]),
    }


def run_baseline(questions: list[BenchmarkQuestion], question_hash: str, checkpoint: Path | None = None) -> dict:
    verified = [question for question in questions if question.verified]
    if not verified:
        raise ValueError("No owner-verified questions. Review eval/questions.jsonl and mark approved items verified.")

    from src.index.corpus_index import (
        CORPUS_INDEX_PATH, CORPUS_REBUILD_COMMAND, CORPUS_TOP_K, CorpusRetriever,
    )
    from src.llm.client import LLMClient
    from src.retrieve.full_text import CONTEXT_BUDGET, TOKENIZER_REVISION, CorpusRAGPipeline, SYSTEM_PROMPT

    if not CORPUS_INDEX_PATH.is_file():
        raise FileNotFoundError(f"Corpus index is missing. Run {CORPUS_REBUILD_COMMAND}.")

    started = datetime.now(timezone.utc)
    with CORPUS_INDEX_PATH.open("rb") as archive:
        index_hash = hashlib.file_digest(archive, "sha256").hexdigest()
    retriever = CorpusRetriever()
    with CORPUS_INDEX_PATH.open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != index_hash:
            raise ValueError("The corpus index changed during startup. Retry the baseline.")
    available = {chunk["paper_id"] for chunk in retriever.index.metadata}
    missing = {pid for question in verified for pid in question.gold_paper_ids} - available
    if missing:
        raise ValueError(f"Gold paper IDs missing from the corpus index: {', '.join(sorted(missing))}.")

    client = LLMClient()
    pipeline = CorpusRAGPipeline(retriever.search, client)
    run_settings = {
        "mode": "Plain RAG",
        "llm_provider": client.provider,
        "llm_model": client.model,
        "embedding_model": retriever.embedder.model_name,
        "embedding_device": retriever.embedder.device,
        "temperature": 0.0,
        "llm_cache_enabled": False,
        "retrieval_top_k": CORPUS_TOP_K,
        "context_budget": CONTEXT_BUDGET,
        "context_tokenizer_revision": TOKENIZER_REVISION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "index_sha256": index_hash,
        "questions_sha256": question_hash,
    }
    rows = []
    if checkpoint is not None and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        if saved["settings"] != run_settings:
            raise ValueError("Checkpoint settings differ. Choose a new output path.")
        started = datetime.fromisoformat(saved["started_at"])
        rows = saved["results"]
        if [row["id"] for row in rows] != [question.id for question in verified[:len(rows)]]:
            raise ValueError("Checkpoint question IDs do not match the benchmark.")
        print(f"Resuming with {len(rows)} completed questions.", flush=True)

    for question in verified[len(rows):]:
        print(f"Evaluating {question.id} ({len(rows) + 1}/{len(verified)})", flush=True)
        rows.append(score_question(question, pipeline.query(question.question, use_cache=False), CORPUS_TOP_K))
        if checkpoint is not None:
            with TemporaryDirectory(dir=checkpoint.parent) as staging:
                staged = Path(staging) / checkpoint.name
                staged.write_text(json.dumps({
                    "started_at": started.isoformat(), "settings": run_settings, "results": rows,
                }, ensure_ascii=False) + "\n")
                staged.replace(checkpoint)
    return {
        "started_at": started.isoformat(),
        "settings": run_settings,
        "verified_questions": len(verified),
        "unverified_questions_skipped": len(questions) - len(verified),
        "summary": summaries(rows),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=settings.BASE_DIR / "eval" / "questions.jsonl")
    parser.add_argument("--output", type=Path, help="Path for a new baseline JSON result")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true", help="Print candidate questions and linked evidence")
    mode.add_argument("--summarize", type=Path, help="Print metrics after the owner adds manual scores")
    args = parser.parse_args()
    if args.output is not None and (args.review or args.summarize):
        parser.error("--output is only for baseline runs")

    try:
        if args.summarize:
            report = json.loads(args.summarize.read_text())
            print(json.dumps(summaries(report["results"]), indent=2))
            return
        questions, digest = load_questions(args.questions)
        if args.review:
            print_review(questions)
            return

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = args.output or settings.BASE_DIR / "eval_runs" / f"plain_rag_{timestamp}.json"
        if output.exists():
            raise FileExistsError(f"Results already exist at {output}; choose a new path.")
        if not any(question.verified for question in questions):
            raise ValueError("No owner-verified questions. Review eval/questions.jsonl and mark approved items verified.")
        output.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = output.with_suffix(output.suffix + ".checkpoint")
        report = run_baseline(questions, digest, checkpoint)
        with TemporaryDirectory(dir=output.parent) as staging:
            staged = Path(staging) / output.name
            staged.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            os.link(staged, output)
        checkpoint.unlink(missing_ok=True)
        print(f"Saved baseline results to {output}")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
