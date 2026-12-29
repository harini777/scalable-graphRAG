# scalable-graphRAG

Ask questions about LLM adaptation and efficiency in a local Streamlit app. Plain RAG retrieves passages from full-text arXiv papers with BGE embeddings and flat FAISS search, then answers with citations to specific PDF pages.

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


## Ask questions in Streamlit

From the activated environment, run these commands after configuring the LLM in `.env`.

```bash
python scripts/ingest.py --limit 20
python -m src.index.build_index --source corpus
python -m streamlit run src/app/streamlit_app.py
```

Open the local URL printed by Streamlit and ask a question such as “How does QLoRA reduce memory usage during fine-tuning?” The answer shows numbered citations, and each source expands to show the paper title, page, passage excerpt, and arXiv link. Latency covers retrieval and answer generation. The token count is the LLM provider’s reported usage for the reply.

The app fits ranked passages into a 3,000-token evidence budget and validates every citation against the passages included in the prompt. It displays “Not found in these papers” when the available evidence is insufficient. The first question downloads the GPT-OSS tokenizer file for budgeting. The app uses this same reference tokenizer across providers and downloads no GPT-OSS model weights. [GPT-OSS tokenizer files](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a)

## Review and run the Plain RAG benchmark

[`eval/questions.jsonl`](eval/questions.jsonl) contains 25 single-paper and 25 multi-paper candidates. Each includes a draft reference answer, gold paper IDs, and PDF page links for review. Check each answer and its gold papers, correct any issues in the JSONL, and set `verified` to `true` only for approved questions.

```bash
python -m src.eval.baseline --review > data/phase4-review.md
python -m src.eval.baseline
```

The baseline requires verified questions and uses fresh LLM calls. It writes a timestamped JSON file under `eval_runs/` with the model, retrieval settings, and fingerprints of the benchmark and index. The report includes paper recall among the first eight retrieved chunks before the context budget is applied, the share of inline citations that resolve to supplied evidence, latency, and provider-reported token usage. Answers without citations are counted separately. The report summarizes single-paper and multi-paper results separately. To resume an interrupted run, repeat the command with the same explicit `--output` path. The runner keeps successful answers in a checkpoint until the final report is saved.

After the run, compare each answer with its reference and fill in `manual_answer_score` in the results file. Use 0 for wrong, 1 for partial, and 2 for correct. The summary command reports how many answers have been scored and computes the average from the scores entered.

```bash
python -m src.eval.baseline --summarize path/to/baseline.json
```

## Build and review the knowledge graph

After paper ingestion, prepare the graph with the configured LLM.

```bash
python scripts/build_graph.py prepare
```

The extractor selects abstract, method, and experiment passages where available. It validates JSON relationship objects and keeps only relationships with a short excerpt found in the cited chunk. Completed papers are checkpointed in `data/graph_extractions.sqlite3`, so repeating the command resumes extraction. The graph snapshot records each relationship's paper ID, chunk ID, PDF page, and evidence quote.

Review `data/merge_suggestions.csv` and set `approved` to `yes` for aliases you want merged, or `no` to reject them. Run `prepare` again to apply those choices to the local snapshot. This reuses the saved extractions.

To load the snapshot, set an initial `NEO4J_PASSWORD` of at least eight characters in `.env`. Start the pinned Neo4j Community container and run the loader once the server is ready.

```bash
docker compose up -d neo4j
python scripts/build_graph.py load
```

Neo4j stores papers, methods, datasets, and tasks. The loader writes the project snapshot in one transaction, uses stable keys for nodes and relationships, and removes superseded project relationships after approved merges. The container binds its ports to localhost and persists its database in a Docker volume. [Neo4j Docker documentation](https://neo4j.com/docs/operations-manual/current/docker/introduction/)

Review all 50 randomly sampled relationships in `data/graph_review.csv` against their linked PDF pages. Set `correct` to `yes` or `no` for each one. Use the notes column to explain errors. After the review, calculate and save the sample precision.

```bash
python scripts/build_graph.py precision
```

The report goes to `data/graph_precision.json`. Precision below 80% calls for revising extraction and reviewing a new sample.
