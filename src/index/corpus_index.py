"""Build and search the exact FAISS index for full-text paper chunks."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from src.config import settings
from src.index.embeddings import EmbeddingModel

# Load PyTorch before FAISS so CPU embedding works with the macOS OpenMP runtimes.
import faiss

from src.index.vector_store import VectorIndex
from src.models import RetrievalResult

CORPUS_INDEX_PATH = settings.DATA_DIR / "indices" / "corpus.zip"
CORPUS_TOP_K = 8
CORPUS_REBUILD_COMMAND = "python -m src.index.build_index --source corpus"


def build_corpus_index(database_path: Path, index_path: Path) -> int:
    if not database_path.is_file():
        raise FileNotFoundError("Corpus database is missing. Run python scripts/ingest.py --limit 20.")
    with closing(sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        metadata = [
            dict(row) for row in db.execute(
                """SELECT c.chunk_id, c.paper_id, c.chunk_index, c.page, c.section, c.text,
                          c.token_count, p.title, p.version, p.url
                   FROM chunks AS c JOIN papers AS p USING (paper_id)
                   ORDER BY c.paper_id, c.chunk_index"""
            )
        ]
    if not metadata:
        raise ValueError("The corpus contains no chunks. Run python scripts/ingest.py --limit 20.")

    embedder = EmbeddingModel(device=settings.DEVICE)
    vectors = embedder.encode(
        [chunk["text"] for chunk in metadata], normalize_embeddings=True,
        use_cache=False, show_progress_bar=True,
    )
    index = VectorIndex(dimension=embedder.dimension)
    if vectors.shape != (len(metadata), index.dimension):
        raise ValueError("The embedding model did not return one vector per corpus chunk.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("The embedding model returned vectors that are not unit-normalized.")
    index.add(vectors, metadata)

    manifest = json.dumps({"model": embedder.model_name, "chunks": index.metadata}, ensure_ascii=False)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    # Publish the FAISS index and its position-to-chunk map as one atomic replacement.
    with TemporaryDirectory(dir=index_path.parent) as staging:
        archive = Path(staging) / index_path.name
        with ZipFile(archive, "w") as bundle:
            bundle.writestr(ZipInfo("index.faiss"), faiss.serialize_index(index.index).tobytes())
            bundle.writestr(ZipInfo("chunks.json"), manifest)
        archive.replace(index_path)
    return index.total_vectors()


def load_corpus_index(index_path: Path) -> tuple[VectorIndex, str]:
    if not index_path.is_file():
        raise FileNotFoundError(f"Corpus index is missing. Run {CORPUS_REBUILD_COMMAND}.")
    try:
        with ZipFile(index_path) as bundle:
            manifest = json.loads(bundle.read("chunks.json"))
            # This file is the local build output, created by build_corpus_index.
            index = faiss.deserialize_index(np.frombuffer(bundle.read("index.faiss"), dtype=np.uint8))
        model = manifest["model"]
        metadata = manifest["chunks"]
        if (
            not isinstance(index, faiss.IndexFlatIP)
            or not isinstance(model, str) or not model
            or not isinstance(metadata, list) or not metadata
            or len(metadata) != index.ntotal
            or len({chunk["chunk_id"] for chunk in metadata}) != index.ntotal
        ):
            raise ValueError("FAISS index and chunk mapping do not match.")
    except (BadZipFile, KeyError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid corpus index at {index_path}. Run {CORPUS_REBUILD_COMMAND}.") from error

    vector_index = VectorIndex(dimension=index.d)
    vector_index.index = index
    vector_index.metadata = metadata
    return vector_index, model


class CorpusRetriever:
    def __init__(self, index_path: Path = CORPUS_INDEX_PATH):
        self.index, model = load_corpus_index(index_path)
        self.embedder = EmbeddingModel(model_name=model, device=settings.DEVICE)
        if self.embedder.dimension != self.index.dimension:
            raise ValueError(f"Embedding dimension changed. Run {CORPUS_REBUILD_COMMAND}.")

    def search(self, question: str) -> list[RetrievalResult]:
        question = question.strip()
        if not question:
            raise ValueError("Enter a non-empty search question.")
        return self.index.search(self.embedder.encode_query(question), top_k=CORPUS_TOP_K)


def search_corpus(question: str, index_path: Path = CORPUS_INDEX_PATH) -> list[RetrievalResult]:
    if not question.strip():
        raise ValueError("Enter a non-empty search question.")
    return CorpusRetriever(index_path).search(question)
