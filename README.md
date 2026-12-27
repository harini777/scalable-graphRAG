# scalable-graphRAG

This project includes a full-text arXiv ingestion pipeline for papers on LLM adaptation and efficiency, and a Plain RAG command-line demo over ten seed abstracts. It uses BGE embeddings, exact FAISS inner-product search over normalized vectors, and a configured LLM to answer questions and reference retrieved paper IDs.

The seed abstracts are for smoke testing. Retrieval uses paper text and metadata such as title and arXiv ID. Seed citation relationships are unverified and are excluded from retrieval and answer evidence. The evaluation runner requires owner-verified questions, and the historical benchmark files are unverified.

## Setup

Python 3.13.5 is the verified development version. From the repository root, create a virtual environment, install the pinned requirements, and create a local configuration file if needed.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Add your Groq key as `GROQ_API_KEY` in `.env`. The default model is `openai/gpt-oss-120b`. To use Ollama, set `LLM_PROVIDER=ollama` and set `LLM_MODEL` to a model installed on your Ollama server. The existing OpenAI integration can also be configured with `LLM_PROVIDER=openai`, `LLM_MODEL`, and `OPENAI_API_KEY`.

## Check the setup

```bash
python -m pytest -q
python -m scripts.check_llm
```

The tests use local fixtures. The smoke script makes a fresh request to the selected provider and prints the reply and its token count.

The shared LLM client retries temporary failures, honors short HTTP 429 retry delays, and exits promptly when Groq reports a daily quota limit. Successful replies and provider-reported token counts are cached in SQLite under `data/cache/`. The cache key includes the provider, model, and both prompts so repeated requests can reuse a reply.

## Run the Plain RAG demo

```bash
python -m src.index.build_index --source seed
python -m src.app.cli
```

The first index build may download the embedding model. Rebuild with the command above if you have an index from an older checkout. The demo still searches the seed abstracts.

## Collect full-text papers

```bash
python scripts/ingest.py --limit 20
```

Ingestion looks up LoRA, QLoRA, and LongLoRA, then searches arXiv for related language-model adaptation papers. It uses a descriptive User-Agent and spaces arXiv requests at least three seconds apart. Versioned PDFs go under `data/raw/pdfs/`, and `data/corpus.sqlite3` stores paper metadata and extracted chunks. The command reuses downloaded PDFs and resumes from papers already in the database. It records failed papers in `data/ingest.log` and keeps processing.

PyMuPDF extracts text by page, removes repeated margin text and bibliography entries, and identifies common section headings. Chunks target 400 BGE text tokens with 60-token overlap within each page and section. The 512-token cap includes special tokens. Each chunk has a paper ID, a section label, and a one-based PDF page number. Equations, tables, and complex page layouts can still produce imperfect text. [arXiv API terms](https://info.arxiv.org/help/api/tou.html) · [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

Print one body-text chunk from each of the three anchor papers for readability review. This command reads SQLite locally.

```bash
python scripts/ingest.py --samples \
  --paper-id 2106.09685 --paper-id 2305.14314 --paper-id 2309.12307
```

## Search the full-text corpus

After ingestion, build the corpus index and search it from the repository root.

```bash
python -m src.index.build_index --source corpus
python scripts/search.py "How does QLoRA reduce the memory needed for fine-tuning?"
```

The builder reads SQLite chunks in paper and chunk order, embeds the passage text with BGE, and stores their normalized vectors in a flat FAISS inner-product index. The archive at `data/indices/corpus.zip` holds both the FAISS index and the mapping from each vector position to its chunk ID and source metadata. Rebuild it after ingesting more papers. [FAISS metric documentation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

The search script applies BGE’s retrieval instruction to the question and prints up to eight chunks in descending similarity order, with their scores, page numbers, sections, and arXiv links. It uses the local embedding model and requires no LLM API key. [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
