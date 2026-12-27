from contextlib import closing
import json
from unittest.mock import Mock
from zipfile import ZipFile

import faiss
import numpy as np
import pytest

from src.index import corpus_index
from src.index.embeddings import EmbeddingModel
from src.ingest.corpus import open_corpus


def test_corpus_index_preserves_chunk_mapping_through_rebuild_and_search(tmp_path, monkeypatch):
    database_path = tmp_path / "corpus.sqlite3"
    index_path = tmp_path / "corpus.zip"
    with closing(open_corpus(database_path)) as db, db:
        for paper_id in ("p2", "p1"):
            db.execute(
                "INSERT INTO papers VALUES (?, 2, ?, '[]', '2025-01-01', ?, 'unused.pdf')",
                (paper_id, f"Title {paper_id}", f"https://arxiv.org/abs/{paper_id}v2"),
            )
            for chunk_index in reversed(range(5)):
                db.execute(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, 'Methods', ?, 24)",
                    (f"{paper_id}-{chunk_index}", paper_id, chunk_index, chunk_index + 1,
                     f"Passage {paper_id}-{chunk_index}"),
                )

    positions = [f"{paper_id}-{i}" for paper_id in ("p1", "p2") for i in range(5)]
    angles = np.linspace(0.8, 0.0, len(positions))
    vectors = np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32)
    model = Mock(model_name="fixture-embedding", dimension=2)
    model.encode.return_value = vectors
    model.encode_query.return_value = vectors[-1]
    monkeypatch.setattr(corpus_index, "EmbeddingModel", Mock(return_value=model))

    assert corpus_index.build_corpus_index(database_path, index_path) == len(positions)
    model.encode.assert_called_once_with(
        [f"Passage {chunk_id}" for chunk_id in positions],
        normalize_embeddings=True, use_cache=False, show_progress_bar=True,
    )
    built_bytes = index_path.read_bytes()
    assert corpus_index.build_corpus_index(database_path, index_path) == len(positions)
    assert index_path.read_bytes() == built_bytes

    index, model_name = corpus_index.load_corpus_index(index_path)
    assert isinstance(index.index, faiss.IndexFlatIP)
    assert model_name == "fixture-embedding"
    assert [entry["chunk_id"] for entry in index.metadata] == positions

    hits = corpus_index.search_corpus("  Which method?  ", index_path)
    assert [hit.chunk_id for hit in hits] == list(reversed(positions))[:8]
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].paper_id == "p2"
    assert hits[0].text == "Passage p2-4"
    assert hits[0].metadata["page"] == 5
    assert hits[0].metadata["section"] == "Methods"
    assert hits[0].metadata["url"] == "https://arxiv.org/abs/p2v2"
    model.encode_query.assert_called_once_with("Which method?")


def test_search_query_adds_bge_instruction(monkeypatch):
    model = EmbeddingModel.__new__(EmbeddingModel)
    model.model_name = "BAAI/bge-small-en-v1.5"
    encode = Mock()
    monkeypatch.setattr(model, "encode", encode)
    model.encode_query("Which method?")
    encode.assert_called_once_with(
        "Represent this sentence for searching relevant passages: Which method?",
        normalize_embeddings=True, use_cache=False,
    )


def test_load_rejects_mismatched_chunk_map(tmp_path):
    index_path = tmp_path / "corpus.zip"
    faiss_index = faiss.IndexFlatIP(2)
    faiss_index.add(np.array([[1, 0], [0, 1]], dtype=np.float32))
    with ZipFile(index_path, "w") as bundle:
        bundle.writestr("index.faiss", faiss.serialize_index(faiss_index).tobytes())
        bundle.writestr("chunks.json", json.dumps({"model": "fixture", "chunks": [{"chunk_id": "a"}]}))

    with pytest.raises(ValueError, match="Invalid corpus index"):
        corpus_index.load_corpus_index(index_path)
