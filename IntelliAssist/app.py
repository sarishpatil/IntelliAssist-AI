"""IntelliAssist AI - Streamlit interface."""
import os

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

import core

st.set_page_config(page_title="IntelliAssist AI", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=core.EMBEDDING_MODEL)


def saved_setting(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except FileNotFoundError:
        return os.getenv(name, default)


def get_llm():
    key = typed_key or saved_setting("GOOGLE_API_KEY")
    if not key:
        st.warning("Add your Gemini API key in the sidebar first.")
        st.stop()
    # without a time limit a slow model leaves the app stuck on "Thinking..."
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=key, timeout=45, max_retries=2)


def run(label, fn):
    """Run a slow step with a spinner and show errors in plain words."""
    try:
        with st.spinner(label):
            return fn()
    except Exception as e:
        text = str(e).lower()
        if "429" in text or "resource_exhausted" in text:
            st.error("Gemini's usage limit was reached. Wait a minute and try again.")
        elif "timeout" in text or "timed out" in text or "deadline" in text:
            st.error("Gemini took too long to reply. Please try again.")
        else:
            st.error(f"Something went wrong: {e}")
        st.stop()


st.markdown(
    """
    <style>
    .hero {padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
           background: linear-gradient(120deg, #1E3A8A, #2F6FEB);}
    .hero h1 {color: #FFFFFF; padding: 0; margin: 0;}
    .hero p {color: #DCE7FF; margin: .4rem 0 0 0;}
    </style>
    <div class="hero"><h1>IntelliAssist AI</h1>
    <p>Ask your documents. See where the answer came from.</p></div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    files = st.file_uploader("Upload documents", type=["pdf", "txt", "docx"],
                             accept_multiple_files=True, max_upload_size=20)
    method = st.radio("Search method", ["Semantic (BERT)", "Keyword (TF-IDF)"])
    # open only when there is no saved key, so visitors don't see a key box they don't need
    with st.expander("Gemini settings", expanded=not saved_setting("GOOGLE_API_KEY")):
        typed_key = st.text_input("Gemini API key", type="password")
        model_name = st.text_input("Gemini model", saved_setting("GEMINI_MODEL", "gemini-3.5-flash-lite"))

st.session_state.setdefault("messages", [])

if not files:
    st.subheader("How to use it")
    steps = [
        ("1. Upload", "Add PDF, TXT or DOCX files from the sidebar."),
        ("2. Ask", "Type a question in plain words."),
        ("3. Check", "Open Sources to see the passage behind the answer."),
    ]
    for column, (title, text) in zip(st.columns(3), steps):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.stop()

signature = tuple(f.file_id for f in files)
if st.session_state.get("signature") != signature:
    def build():
        docs = [d for f in files for d in core.load_file(f.name, f.getvalue())]
        if not docs:
            raise ValueError("No readable text found. Scanned PDFs (images) are not supported.")
        return docs, core.Index(core.split(docs), get_embeddings())

    st.session_state.docs, st.session_state.index = run("Reading and indexing...", build)
    st.session_state.signature = signature
    st.session_state.messages = []
    st.session_state.results = {}

docs, index = st.session_state.docs, st.session_state.index
names = list(dict.fromkeys(d.metadata["source"] for d in docs))
chat_tab, search_tab, summary_tab, analysis_tab = st.tabs(["Chat", "Search", "Summary", "Sentiment & Intent"])


def show_sources(hits):
    with st.expander("Sources"):
        for i, d in enumerate(hits, 1):
            with st.container(border=True):
                st.markdown(f"**[{i}] {core.label(d)}**")
                st.text(d.page_content)


with chat_tab:
    history_box = st.container()
    question = st.chat_input("Ask about your documents")
    with history_box:
        for m in st.session_state.messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("sources"):
                    show_sources(m["sources"])
        if question:
            llm = get_llm()
            st.chat_message("user").markdown(question)
            with st.chat_message("assistant"):
                reply, hits = run("Thinking...", lambda: core.answer(
                    llm, index, question, st.session_state.messages, method))
                st.markdown(reply)
                if hits:
                    show_sources(hits)
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": reply, "sources": hits},
            ]
    if st.session_state.messages:
        transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages)
        st.download_button("Download conversation", transcript, "conversation.txt")
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

with search_tab:
    query = st.text_input("Find passages (no API key needed)")
    if query:
        hits = index.search(query, method, k=5)
        if not hits:
            st.write("No matching passages.")
        for d in hits:
            with st.container(border=True):
                st.markdown(f"**{core.label(d)}**")
                st.text(d.page_content)


def tool_tab(button, function):
    name = st.selectbox("Document", names, key=button)
    if st.button(button):
        text = "\n".join(d.page_content for d in docs if d.metadata["source"] == name)
        if len(text) > core.MAX_CHARS:
            st.info(f"Long document: only the first {core.MAX_CHARS:,} characters are used.")
        llm = get_llm()
        st.session_state.results[button, name] = run("Working...", lambda: function(llm, text))
    # kept in the session so the result is still there after using another tab
    if (button, name) in st.session_state.results:
        st.markdown(st.session_state.results[button, name])


with summary_tab:
    tool_tab("Summarise", core.summarise)
with analysis_tab:
    tool_tab("Analyse", core.analyse)
