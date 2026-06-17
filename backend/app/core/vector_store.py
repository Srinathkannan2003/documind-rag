"""
Thread-safe wrapper around a persisted FAISS vector store.

Responsibilities:
- Load an existing FAISS index from disk on startup (if one exists).
- Add new document chunks (creating the index lazily on the first upload).
- Persist the index to disk after every write, so the knowledge base
  survives process restarts and container redeploys.
- Expose a LangChain-compatible retriever for the RAG pipeline.
"""

import threading
from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.logger import get_logger

logger = get_logger(__name__)

_INDEX_FILE_NAME = "index.faiss"


class VectorStoreManager:
    """Manages the lifecycle of a single FAISS index used as the document knowledge base."""

    def __init__(self, embeddings: Embeddings, persist_dir: Path):
        self._embeddings = embeddings
        self._persist_dir = persist_dir
        self._lock = threading.Lock()
        self._store: Optional[FAISS] = None
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        index_path = self._persist_dir / _INDEX_FILE_NAME
        if not index_path.exists():
            logger.info("No existing FAISS index found at %s; starting empty.", self._persist_dir)
            return
        try:
            self._store = FAISS.load_local(
                str(self._persist_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info("Loaded existing FAISS index from %s", self._persist_dir)
        except Exception:
            logger.exception("Failed to load existing FAISS index; starting empty.")
            self._store = None

    @property
    def is_ready(self) -> bool:
        """True once at least one document has been indexed."""
        return self._store is not None

    def add_documents(self, documents: List[Document]) -> None:
        """Embed and add chunks to the index, then persist to disk."""
        if not documents:
            return
        with self._lock:
            if self._store is None:
                self._store = FAISS.from_documents(documents, self._embeddings)
            else:
                self._store.add_documents(documents)

            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._store.save_local(str(self._persist_dir))
            logger.info(
                "Persisted FAISS index with %d new chunks -> %s",
                len(documents),
                self._persist_dir,
            )

    def as_retriever(self, k: int = 4):
        """Return a LangChain retriever over the current index."""
        if self._store is None:
            raise RuntimeError("Vector store has no documents indexed yet.")
        return self._store.as_retriever(search_kwargs={"k": k})
