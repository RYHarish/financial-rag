# Architecture Note

## Design Choices

1. **Unified Retrieval Pipeline**:
   - The retrieval pipeline (`app/rag_pipeline.py`) acts as the canonical entry point for Q&A, the Streamlit UI, and the RAGAS evaluation script. This ensures consistency across all modes of usage.
   - It seamlessly integrates query rewriting, hybrid retrieval, guardrail checking, cross-encoder reranking, and citation enrichment into a single flow.

2. **Section-Aware Ingestion**:
   - Instead of blindly chunking raw HTML or text, the system uses chained regex markers (e.g., "Item 1A", "Item 7") to parse SEC 10-K filings into logical sections (`risk_factors`, `management_discussion`, `revenue`, `financial_statements`) via `app/section_parser.py`.
   - The revenue section is explicitly enriched with a structured geographic segment summary derived directly from tables. This helps the LLM answer quantitative questions like "highest growth" vs "largest dollar increase" which usually fail with plain text extraction.

3. **Hybrid Retrieval with Finance Intent Boosts**:
   - Combines semantic search (BGE-large) and keyword search (BM25) to capture both conceptual meaning and exact financial terminology.
   - Intent boosting (`app/finance_intent.py`) dynamically increases chunk scores if the query intent matches the chunk's section. For instance, queries containing "risks" or "uncertainty" apply a 1.25x multiplier to chunks from the `risk_factors` section.

4. **Context and Domain Guardrails**:
   - Pre-retrieval: Checks if the query is finance-related and prevents processing unrelated queries.
   - Post-retrieval: Validates that the retrieved context has a minimum relevance score before invoking the LLM, effectively reducing hallucinations on out-of-domain queries.

## Trade-offs

1. **Precision vs. Recall in Chunking**:
   - **Trade-off**: By restricting ingestion to specific SEC Items (1A, 7, 7A, 8, 9), the system removes noise from the table of contents, exhibit lists, and legal boilerplate.
   - **Cost**: The system intentionally skips other sections (e.g., Item 1 Business description), which means it might miss context for certain general questions.

2. **Latency vs. Accuracy**:
   - **Trade-off**: The pipeline chains multiple model calls per request (Azure OpenAI for rewrite $\rightarrow$ Semantic Embeddings $\rightarrow$ BM25 $\rightarrow$ Cross-encoder Reranking $\rightarrow$ LLM Generation).
   - **Cost**: This leads to increased end-to-end latency. Caching logic (`app/retrieval_cache.py`) is introduced to mitigate this for repeated or similar queries, but cold-start latency remains a trade-off for higher accuracy.

## Limitations

1. **Tabular Data Understanding**:
   - While `section_parser.py` explicitly parses geographic segment tables into structured text, it does not generalize to all complex financial tables (e.g., multi-year consolidated balance sheets or cash flows). Complex reasoning across large tables may still be inaccurate.
   
2. **Context Window Exclusions**:
   - Cross-encoder reranking and strict Top-K cutoffs (Top 4 chunks) might exclude a chunk that has a lower semantic score but contains a crucial piece of a multi-hop reasoning puzzle.
   
3. **Regex-Based Extraction Brittleness**:
   - Section boundaries and revenue extraction rely heavily on regex heuristics tailored to Apple's 10-K structure. If another company (or Apple in the future) substantially changes their header formats, the ingestion pipeline may misidentify or completely miss sections.
