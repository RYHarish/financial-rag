# Financial RAG Assistant

A retrieval-augmented generation (RAG) system for answering questions about **Apple SEC 10-K filings** (2020–2025). The pipeline ingests HTML filings, chunks them by financial section, stores embeddings in ChromaDB, and answers questions using a **unified retrieval pipeline** (rewrite → hybrid search → rerank → generate) with citations, guardrails, evaluation labels, and observability.

## Features

| Capability | Description |
|--------------|-------------|
| **Section-aware ingestion** | Item 1A, MD&A, revenue tables, Item 8 via `section_parser.py` |
| **Unified retrieval pipeline** | Single path in `rag_pipeline.py` for QA, Streamlit, and evaluation |
| **Chunk-level citations** | `citation_id`, year, section, chunk_id, paragraph, file in context & UI |
| **Evaluation ground truth** | `evaluation_ground_truth.json` — real reference labels (not self-generated answers) |
| **Rich chunk metadata** | `paragraph_index`, `doc_structure`, `global_chunk_id` |
| **Finance-intent boosting** | Query-aware section weighting in `finance_intent.py` |
| **Retrieval trace** | Top-k scores and previews; enable with sidebar or `RAG_DEBUG=1` |
| **Latency tracking** | rewrite / retrieval / rerank / LLM timings (ms) |
| **Streamlit citations panel** | Expandable sources with scores and metadata |
| **Caching** | Query-embedding cache + retrieval result cache |
| **Experiment tracking** | Runs logged to `logs/experiments.jsonl` with prompt/model versions |

## Architecture

```mermaid
flowchart TB
    subgraph ingest [Ingestion]
        A[HTML 10-Ks] --> B[section_parser]
        B --> C[chunk_html]
        C --> D[embed_store_html]
        D --> E[(ChromaDB)]
    end

    subgraph pipeline [Unified pipeline - rag_pipeline.py]
        F[Question] --> G[Guardrails]
        G --> H[Query rewriter]
        H --> I[Hybrid retriever + intent boost + cache]
        I --> J[Guardrails score check]
        J --> K[Reranker]
        K --> L[Citations + trace + timings]
    end

    L --> M[Azure OpenAI - qa_chain]
    M --> N[Answer + SOURCE citations]
```

**For more details on design choices, trade-offs, and limitations, please see the [Architecture Note](architecture_note.md).**

## Prerequisites

- **Python 3.11+**
- **Azure OpenAI** chat deployment
- Apple 10-K HTML files in `data/raw/apple/` (2020–2025)
- ~1–2 GB disk for embedding models (first run)

## Project structure

```
financial-rag/
├── .env
├── requirements.txt
├── evaluation_questions.txt
├── evaluation_ground_truth.json   # Reference labels for RAGAS
├── evaluation_results.csv         # Output from evaluate_rag.py
├── evaluation_report.md           # RAGAS metrics summary & test questions
├── architecture_note.md           # Design choices, trade-offs, limitations
├── logs/
│   └── experiments.jsonl          # Prompt/model/timing experiment log
├── data/
│   ├── raw/apple/
│   └── processed/
├── vectorstore/
└── app/
    ├── section_parser.py
    ├── chunk_metadata.py
    ├── chunk_html.py
    ├── embed_store_html.py
    ├── chroma_client.py
    ├── rag_pipeline.py            # Canonical retrieval flow
    ├── citations.py
    ├── finance_intent.py
    ├── retrieval_cache.py
    ├── rag_trace.py
    ├── perf_tracking.py
    ├── experiments.py
    ├── ground_truth.py
    ├── hybrid_retriever.py
    ├── reranker.py
    ├── query_rewriter.py
    ├── guardrails.py
    ├── qa_chain.py
    ├── evaluate_rag.py
    ├── streamlit_app.py
    └── verify_features.py
```

## Setup

```bash
cd "/path/to/financial-rag"
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create `.env` at project root:

```env
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_OPENAI_DEPLOYMENT=your_chat_deployment_name
```

Optional:

```env
RAG_DEBUG=1    # Log retrieval trace to console
```

## Indexing

Rebuild after changing `section_parser.py` or `chunk_html.py`:

```bash
python app/chunk_html.py
python app/embed_store_html.py   # deletes & rebuilds Chroma collection
```

Chunk metadata stored per document:

| Field | Example |
|-------|---------|
| `year` | `2024` |
| `section` | `revenue` |
| `chunk_id` | `0` |
| `paragraph_index` | `0` |
| `doc_structure` | `item_7_mda_revenue_tables` |
| `global_chunk_id` | `42` |
| `citation_id` | `2024_revenue_0` |

## Run

### Verify features (no Azure)

```bash
python app/verify_features.py
python app/test_section_parser.py
```

### Streamlit UI

```bash
streamlit run app/streamlit_app.py
```

- **Answer** with `[SOURCE N]` citations
- **Sources & Citations** — expandable panel with citation ID, year, section, chunk, scores
- **Latency** — rewrite / retrieval / rerank / LLM / total (ms)
- **Retrieval trace** — optional debug JSON (sidebar checkbox or `RAG_DEBUG=1`)

### CLI Q&A

```bash
python app/qa_chain.py
```

### RAGAS evaluation

Uses `ask_question()` (same pipeline as UI) and **`evaluation_ground_truth.json`** for labels:

```bash
python app/evaluate_rag.py
```

Outputs `evaluation_results.csv`. Edit `evaluation_ground_truth.json` to refine reference answers.

**For a summary of the latest evaluation metrics (Faithfulness, Answer Relevancy, Context Precision, Context Recall) and the list of 20 test questions, please refer to the [Evaluation Report](evaluation_report.md).**

## Unified retrieval pipeline

All consumers call `rag_pipeline.run_retrieval_pipeline()`:

1. Financial-domain guardrail  
2. Query rewrite (Azure)  
3. Hybrid retrieval — semantic + BM25 + section + **finance-intent** boosts  
4. Retrieval **cache** (optional, on by default)  
5. Context score guardrail  
6. Cross-encoder rerank (top 4)  
7. Citation enrichment + optional **trace** + **timings**

Generation (`qa_chain.ask_question`) adds step 8: grounded LLM answer with `[SOURCE N]` cites.

## Citations

Each retrieved chunk gets:

- **Citation ID**: `{year}_{section}_{chunk_id}` (e.g. `2024_revenue_0`)
- **Label**: `2024 | Item 7 — MD&A (Revenue / Segments) | chunk 0 | ¶0 | 2024_10k.html`

The LLM sees full headers in context; Streamlit shows the same in expanders.

## Experiment tracking

Every `ask_question()` logs to `logs/experiments.jsonl`:

- `prompt_version`, `pipeline_version`, `retrieval_version`
- `model_version` (Azure deployment name)
- query, status, citation IDs, `timings_ms`

Compare runs after changing prompts or models in `experiments.py`.

## Models

| Component | Model |
|-----------|--------|
| Embeddings | `BAAI/bge-large-en-v1.5` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Azure OpenAI (`AZURE_OPENAI_DEPLOYMENT`) |
| RAGAS eval embeddings | `all-MiniLM-L6-v2` |

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Collection does not exist` | Run `chunk_html.py` then `embed_store_html.py` |
| `capture() takes 1 positional argument` | `pip install 'posthog>=2.4.0,<6.0.0'` |
| Wrong segment answer | Re-index; check structured segment summary in revenue chunks |
| Garbled sources | Re-run `embed_store_html.py` |
| No ground-truth in eval | Ensure question text matches `evaluation_ground_truth.json` exactly |
| Stale cache after re-index | Restart Python or call `retrieval_cache.clear_retrieval_cache()` |
| Streamlit `torch.classes` error | Run from project root; `.streamlit/config.toml` sets `fileWatcherType = "none"` |

## License

Educational / course project. SEC filings are public; comply with your use case and provider terms.
