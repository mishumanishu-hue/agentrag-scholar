"""Web page (frontend) for AgentRAG Scholar: runs the full 4-agent pipeline."""
import os
import tempfile
import streamlit as st

import rag
from pipeline import full_app
from guardrails import check_question

st.set_page_config(page_title="AgentRAG Scholar", page_icon="📚", layout="wide")
# ---------- user's own API key ----------
user_key = st.sidebar.text_input(
    "Your Gemini API key",
    type="password",
    help="Free key: aistudio.google.com/apikey",
)
if user_key:
    rag.set_api_key(user_key)
elif not rag._key:
    st.sidebar.warning("Please enter your Gemini API key to use this app.")
    st.info("Enter your free Gemini API key in the left sidebar to start.")
    st.stop()

# ---------- left side: the document ----------
with st.sidebar:
    st.header("1. Your document")
    pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if st.button("Index document", use_container_width=True, disabled=pdf is None):
        with st.spinner("Reading and indexing the PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                f.write(pdf.getbuffer())
                path = f.name
            try:
                n = rag.ingest(path, pdf.name)
                st.success(f"Done: {n} chunks added.")
            except Exception as e:
                st.error(f"Could not index the PDF: {e}")
            finally:
                os.remove(path)
    st.caption(f"Chunks in the database: {rag.get_col().count()}")
    if st.button("Clear database", use_container_width=True):
        rag.reset()
        st.rerun()
    st.divider()
    st.caption("Settings")
    st.write(f"Chunk size: {rag.SETTINGS['chunk_size']}")
    st.write(f"Overlap: {rag.SETTINGS['overlap']}")
    st.write(f"Top-k: {rag.SETTINGS['top_k']}")
    st.write(f"Model: {rag.MODEL}")

# ---------- main page ----------
st.title("📚 AgentRAG Scholar")
st.caption(
    "Ask questions from your PDF. Every answer shows the page number. "
    "If the answer is not in the PDF, the tool says so."
)

question = st.text_area(
    "2. Ask a question",
    placeholder="Example: Compare K-means and K-medoids",
    height=90,
)
ask = st.button("Ask", type="primary")

if ask:
    ok, msg = check_question(question)
    if not ok:
        st.error(msg)
    elif rag.get_col().count() == 0:
        st.warning("Please upload and index a PDF first (left side).")
    else:
        with st.spinner(
            "The Planner, Retriever, Writer and Critic are working "
            "(about 30 to 40 seconds)..."
        ):
            out = full_app.invoke(
                {"question": question, "tries": 0, "feedback": ""}
            )
        c1, c2, c3 = st.columns(3)
        c1.metric("Critic score", f"{out['score']} / 10")
        c2.metric("Tries", out["tries"])
        c3.metric("First-try score", f"{out.get('first_score', out['score'])} / 10")

        tab1, tab2, tab3 = st.tabs(["Answer", "How it was found", "Critic feedback"])
        with tab1:
            st.markdown(out["answer"])
        with tab2:
            st.subheader("Planner: sub-questions")
            for s in out["sub_questions"]:
                st.write("-", s)
            st.subheader("Retriever: chunks and pages")
            for c in out["chunks"]:
                with st.expander(f"{c['source']} - Page {c['page']}"):
                    st.write(c["text"])
        with tab3:
            st.write(out["feedback"])
            st.caption("The Critic is also an AI, so the score is a guide, not a proof.")