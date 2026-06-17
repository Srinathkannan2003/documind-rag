"""
DocuMind — Streamlit frontend.

A single-page app with:
- A sidebar for uploading PDFs (and seeing backend health / indexed docs).
- A main chat interface with persistent on-screen history.
- Expandable source citations under every assistant answer.

The frontend talks to the FastAPI backend purely over HTTP (no shared
state), so it can be deployed and scaled independently of the backend.
"""

import os
from typing import Optional

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
REQUEST_TIMEOUT = 120

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")

# --- Session state ---
if "session_id" not in st.session_state:
    st.session_state.session_id: Optional[str] = None
if "messages" not in st.session_state:
    st.session_state.messages = []  # list[{"role", "content", "sources"?}]
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []  # list[dict from /upload response]


# --- Backend helpers ---
def check_backend_health() -> Optional[dict]:
    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def upload_pdf(file) -> Optional[dict]:
    try:
        files = {"file": (file.name, file.getvalue(), "application/pdf")}
        resp = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.HTTPError as exc:
        detail = exc.response.json().get("message", str(exc)) if exc.response is not None else str(exc)
        st.error(f"Upload failed: {detail}")
        return None
    except requests.RequestException as exc:
        st.error(f"Could not reach backend: {exc}")
        return None


def ask_question(question: str) -> Optional[dict]:
    try:
        payload = {"question": question, "session_id": st.session_state.session_id}
        resp = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.HTTPError as exc:
        detail = exc.response.json().get("message", str(exc)) if exc.response is not None else str(exc)
        st.error(f"Chat request failed: {detail}")
        return None
    except requests.RequestException as exc:
        st.error(f"Could not reach backend: {exc}")
        return None


def render_sources(sources: list) -> None:
    if not sources:
        return
    with st.expander(f"📚 Source references ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            page = src.get("page")
            page_info = f", page {page + 1}" if page is not None else ""
            st.markdown(f"**[{i}] {src['source']}{page_info}**")
            st.caption(src["content"])


# --- Sidebar: status + upload ---
with st.sidebar:
    st.title("📄 DocuMind")
    st.caption("Chat with your PDF documents using RAG")

    health = check_backend_health()
    if health:
        icon = "🟢" if health.get("vector_store_ready") else "🟡"
        st.markdown(f"{icon} Backend: **{health.get('status')}**")
        if not health.get("vector_store_ready"):
            st.caption("No documents indexed yet — upload a PDF to get started.")
    else:
        st.markdown("🔴 Backend unreachable")
        st.caption(f"Tried: {BACKEND_URL}")

    st.divider()
    st.subheader("Upload a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file is not None and st.button("Upload & Index", use_container_width=True):
        with st.spinner("Extracting, chunking, and embedding document..."):
            result = upload_pdf(uploaded_file)
        if result:
            st.success(f"Indexed '{result['filename']}' ({result['chunks']} chunks)")
            st.session_state.uploaded_docs.append(result)

    if st.session_state.uploaded_docs:
        st.divider()
        st.subheader("Indexed documents")
        for doc in st.session_state.uploaded_docs:
            st.markdown(f"- **{doc['filename']}** — {doc['pages']} pages, {doc['chunks']} chunks")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()


# --- Main chat interface ---
st.header("Chat with your documents")

if not st.session_state.messages:
    st.info("Upload a PDF on the left, then ask a question about it below.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

question = st.chat_input("Ask a question about your uploaded documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = ask_question(question)
        if result:
            st.session_state.session_id = result["session_id"]
            st.markdown(result["answer"])
            render_sources(result.get("sources", []))
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                }
            )
        else:
            st.session_state.messages.append(
                {"role": "assistant", "content": "⚠️ Failed to get a response from the backend."}
            )
