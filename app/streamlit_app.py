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
    layout="wide"
)

st.title("📈 Financial RAG Assistant")

st.markdown("""
Ask questions about Apple's 10-K filings
from 2020–2025.
""")

st.sidebar.header("About")

st.sidebar.markdown("""
This RAG system includes:

- HTML financial filing ingestion
- Chunked vector retrieval
- Query rewriting
- CrossEncoder reranking
- Grounded LLM responses
- Source citations
""")

st.sidebar.subheader("Example Questions")

example_questions = [
    "What caused revenue growth?",
    "What risks were mentioned?",
    "Why did profits decline?",
    "What impacted gross margins?",
    "Which segment contributed most to growth?"
]

for q in example_questions:
    st.sidebar.write(f"- {q}")

query = st.text_area(
    "Enter your financial question:",
    height=120
)

if st.button("Generate Answer"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Loading models and generating answer..."):

            try:
                from qa_chain import ask_question

                result = ask_question(query)

                st.subheader("Rewritten Query")
                st.info(result["rewritten_query"])

                st.subheader("Answer")
                st.write(result["answer"])

                st.subheader("Retrieved Sources")

                sources = result.get("source_metadata") or []

                for idx, context in enumerate(result["contexts"]):

                    label = f"Source {idx + 1}"

                    if idx < len(sources):
                        meta = sources[idx]
                        label += (
                            f" — {meta.get('year', '?')} / "
                            f"{meta.get('section', '?')}"
                        )

                    with st.expander(label):
                        st.write(context)

            except Exception as e:
                st.error(f"Error: {str(e)}")
