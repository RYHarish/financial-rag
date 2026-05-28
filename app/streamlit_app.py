import json
import sys
from pathlib import Path

import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent

if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

st.set_page_config(
    page_title="Financial RAG Assistant",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Financial RAG Assistant")

st.markdown("""
Ask questions about Apple's 10-K filings (2020–2025).
Answers include chunk-level citations with year, section, and source file.
""")

st.sidebar.header("About")
st.sidebar.markdown("""
**Pipeline features**
- Unified retrieval (rewrite → hybrid → rerank)
- Finance-intent boosting
- Chunk-level citations
- Retrieval trace & latency metrics
- Result caching
""")

st.sidebar.subheader("Example Questions")
for q in [
    "What caused revenue growth?",
    "What risks were mentioned?",
    "Which segment contributed most to growth?",
]:
    st.sidebar.write(f"- {q}")

show_trace = st.sidebar.checkbox("Show retrieval trace", value=False)
show_timings = st.sidebar.checkbox("Show latency breakdown", value=True)

query = st.text_area("Enter your financial question:", height=120)

if st.button("Generate Answer"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Loading models and generating answer..."):

            try:
                from qa_chain import ask_question

                result = ask_question(query)

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Rewritten Query")
                    st.info(result.get("rewritten_query") or "—")

                with col2:
                    st.subheader("Status")
                    st.write(result.get("status", "unknown"))
                    intents = result.get("finance_intents") or []
                    if intents:
                        st.caption(f"Finance intents: {', '.join(intents)}")

                st.subheader("Answer")
                st.write(result.get("answer", ""))

                if show_timings and result.get("timings_ms"):
                    st.subheader("Latency (ms)")
                    timings = result["timings_ms"]
                    tcols = st.columns(5)
                    labels = [
                        ("Rewrite", "rewrite_ms"),
                        ("Retrieval", "retrieval_ms"),
                        ("Rerank", "rerank_ms"),
                        ("LLM", "generation_ms"),
                        ("Total", "total_ms"),
                    ]
                    for col, (label, key) in zip(tcols, labels):
                        col.metric(label, f"{timings.get(key, 0):.0f}")

                st.subheader("Sources & Citations")

                citations = result.get("citations") or []

                if not citations:
                    for idx, context in enumerate(result.get("contexts") or []):
                        with st.expander(f"Source {idx + 1}"):
                            st.write(context)
                else:
                    for cite in citations:
                        header = (
                            f"**[SOURCE {cite['source_num']}]** "
                            f"`{cite.get('citation_id', '')}`"
                        )
                        sub = (
                            f"{cite.get('year')} · {cite.get('section')} · "
                            f"chunk {cite.get('chunk_id')} · ¶{cite.get('paragraph_index')}"
                        )
                        scores = []
                        if cite.get("rerank_score") is not None:
                            scores.append(f"rerank={cite['rerank_score']:.3f}")
                        if cite.get("semantic_score") is not None:
                            scores.append(f"semantic={cite['semantic_score']:.3f}")
                        if cite.get("bm25_score") is not None:
                            scores.append(f"bm25={cite['bm25_score']:.3f}")

                        with st.expander(f"{header} — {sub}"):
                            st.caption(" | ".join(scores) if scores else cite.get("citation_label"))
                            st.caption(f"File: {cite.get('source_file')} · {cite.get('doc_structure')}")
                            st.write(cite.get("text", ""))

                if show_trace and result.get("trace"):
                    st.subheader("Retrieval trace (debug)")
                    st.json(result["trace"])

                    with st.expander("Trace JSON (copy)"):
                        st.code(json.dumps(result["trace"], indent=2), language="json")

            except Exception as e:
                st.error(f"Error: {str(e)}")
