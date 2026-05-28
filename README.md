# Financial RAG Assistant

A retrieval-augmented generation (RAG) system for answering questions about **Apple SEC 10-K filings** (2020–2025). The pipeline ingests HTML filings, chunks them by financial section, stores embeddings in ChromaDB, and answers questions using hybrid retrieval, cross-encoder reranking, and Azure OpenAI—with guardrails and source citations.

## Features

- HTML 10-K ingestion with section-aware chunking (Risk Factors, MD&A, Financial Statements)
- Dense retrieval (`BAAI/bge-large-en-v1.5`) + BM25 hybrid search with section boosting
- Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- Azure OpenAI query rewriting and grounded answer generation
- Guardrails for out-of-scope queries and low-confidence retrieval
- Streamlit web UI with rewritten query, answer, and expandable sources
- RAGAS evaluation over a fixed question set

## Architecture

```mermaid
flowchart LR
    A[HTML 10-Ks] --> B[chunk_html.py]
    B --> C[Chunks]
    C --> D[embed_store_html.py]
    D --> E[(ChromaDB)]
    F[Question] --> G[Guardrails]
    G --> H[Query rewriter]
    H --> I[Hybrid retriever]
    I --> J[Reranker]
    J --> K[Azure OpenAI]
    K --> L[Answer + sources]
```

## Prerequisites

- **Python 3.11+** (project uses a local `venv`)
- **Azure OpenAI** deployment with chat completions access
- **Disk space** for embedding models (~1–2 GB on first run; downloaded automatically)
- Apple 10-K HTML files under `data/raw/apple/` (included for 2020–2025)

## Project structure

```
financial-rag/
├── .env                      # Azure credentials (not committed)
├── requirements.txt
├── evaluation_questions.txt
├── evaluation_results.csv    # Output from evaluate_rag.py
├── data/
│   ├── raw/apple/            # Source HTML filings
│   └── processed/            # Cleaned full-text extracts
├── vectorstore/              # ChromaDB persistence (created by indexing)
├── app/
│   ├── section_parser.py     # Item 1A / 7 / 7A / 8 boundaries + revenue slice
│   ├── chunk_html.py         # Parse, section-split, chunk
│   ├── embed_store_html.py   # Embed chunks into Chroma
│   ├── hybrid_retriever.py   # Semantic + BM25 retrieval
│   ├── reranker.py           # Cross-encoder reranking
│   ├── query_rewriter.py     # Azure query rewriting
│   ├── guardrails.py         # Domain and confidence checks
│   ├── qa_chain.py           # End-to-end Q&A pipeline
│   ├── streamlit_app.py      # Web UI
│   └── evaluate_rag.py       # RAGAS evaluation
└── venv/                     # Virtual environment
```

## Setup

### 1. Clone and enter the project

```bash
cd "/path/to/financial-rag"
```

### 2. Create and activate a virtual environment

```bash
python3.11 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the **project root** (same directory as `requirements.txt`):

```env
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT=your_chat_deployment_name
```

| Variable | Description |
|----------|-------------|
| `AZURE_OPENAI_API_KEY` | API key for your Azure OpenAI resource |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL |
| `AZURE_OPENAI_API_VERSION` | API version (must match your deployment) |
| `AZURE_OPENAI_DEPLOYMENT` | Name of your chat model deployment |

> **Important:** Always run commands from the **project root**. ChromaDB uses a relative path (`./vectorstore`). Running from `app/` would create or use a different database directory.

## Indexing (first-time setup)

If `vectorstore/` does not exist or you need to rebuild the index:

### Step 1 — Chunk the filings

Parses HTML from `data/raw/apple/` using `app/section_parser.py`, which extracts four section types from cleaned text (avoiding TOC false matches):

| Section | Source |
|---------|--------|
| `risk_factors` | Item 1A → Item 7 |
| `management_discussion` | Item 7 → Item 7A |
| `revenue` | MD&A segment/product sales tables |
| `financial_statements` | Item 8 → Item 9 |

Writes cleaned full text to `data/processed/` and builds in-memory chunks.

```bash
python app/chunk_html.py
python app/test_section_parser.py   # optional: verify section sizes per year
```

### Step 2 — Embed and store in ChromaDB

Embeds chunks with `BAAI/bge-large-en-v1.5` and stores them in collection `apple_financial_reports`.

```bash
python app/embed_store_html.py
```

This rebuilds the full index (deletes the old Chroma collection first). Run it after changing `section_parser.py` or `chunk_html.py`.

On first run, embedding models are downloaded from Hugging Face; this can take several minutes.

After indexing, you should see `vectorstore/chroma.sqlite3` at the project root.

## Run instructions

### Streamlit UI (recommended)

Run from the **project root** (uses `.streamlit/config.toml` to avoid a known PyTorch file-watcher issue):

```bash
streamlit run app/streamlit_app.py
```

Open the URL shown in the terminal (typically http://localhost:8501). Enter a financial question and click **Generate Answer**.

The first question may take a minute while embedding and reranker models load.

Example questions:

- What caused revenue growth?
- What risks were mentioned?
- Why did profits decline?
- What impacted gross margins?
- Which segment contributed most to growth?

### Interactive CLI

```bash
python app/qa_chain.py
```

Type a question at the `Ask:` prompt. Enter `exit` or `quit` to stop.

### Smoke tests

Run individual component tests from the project root:

```bash
python app/test_hybrid.py
python app/test_reranker.py
python app/test_rewriter.py
python app/test_qa.py
```

### RAGAS evaluation

Runs the full pipeline on `evaluation_questions.txt` and writes metrics to `evaluation_results.csv`:

```bash
python app/evaluate_rag.py
```

This calls Azure OpenAI for each question and may take several minutes. Requires a valid `.env` and an indexed `vectorstore/`.

## How a question is answered

1. **Guardrails** — Rejects non-financial queries; checks that top retrieval score meets a minimum threshold.
2. **Query rewriting** — Azure OpenAI rewrites the question for better retrieval.
3. **Hybrid retrieval** — Combines Chroma semantic search (top 50) with BM25, weighted 80/20, with optional section boosts.
4. **Reranking** — Cross-encoder selects the top 4 chunks.
5. **Generation** — Azure OpenAI answers using only retrieved context, with `[SOURCE X]` citations.

## Models used

| Component | Model |
|-----------|--------|
| Embeddings | `BAAI/bge-large-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Azure OpenAI (deployment from `.env`) |

## Troubleshooting

| Issue | Likely cause | Fix |
|-------|----------------|-----|
| `Collection apple_financial_reports does not exist` | Index not built | Run `chunk_html.py` then `embed_store_html.py` from project root |
| Empty or wrong answers | Wrong working directory | `cd` to project root before running any command |
| Azure authentication errors | Invalid or missing `.env` | Verify all four `AZURE_*` variables |
| Slow first query | Model download / load | Wait for embedding and reranker models to load; subsequent queries are faster |
| `torch.classes` / `__path__._path` in Streamlit logs | Streamlit file watcher + PyTorch | Run from project root; `.streamlit/config.toml` sets `fileWatcherType = "none"` |
| `capture() takes 1 positional argument` (Chroma telemetry) | Harmless telemetry bug | Disabled via env vars in `hybrid_retriever.py`; safe to ignore if app still works |
| Wrong segment answer (e.g. Japan vs Americas) | Stale index or % vs $ confusion | Re-run `embed_store_html.py`; revenue chunks include a structured segment summary |
| Garbled source text (`178,3537178`) | Old/corrupt chunks in vectorstore | Re-run `embed_store_html.py` to rebuild the collection |
| `Query is out of financial domain scope` | Guardrail keyword check | Rephrase using financial terms (revenue, risk, margin, 10-K, etc.) |

## Data sources

Place Apple 10-K HTML files in `data/raw/apple/` using the naming pattern:

```
2020_10k.html
2021_10k.html
...
2025_10k.html
```

The year is parsed from the filename prefix.

## License

Educational / course project. SEC filings are public documents; ensure compliance with your use case and provider terms of service.
