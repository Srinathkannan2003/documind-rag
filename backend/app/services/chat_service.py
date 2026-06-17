"""
Chat orchestration service.

Owns session lifecycle and glues the RAG pipeline to the chat history
store: looks up prior turns, runs retrieval + generation, persists the
new turn, and formats source documents for the API response.
"""

import uuid
from typing import List, Optional

from app.core.chat_memory import ChatHistoryStore
from app.core.rag_pipeline import RAGPipeline
from app.logger import get_logger

logger = get_logger(__name__)


class ChatService:
    def __init__(self, rag_pipeline: RAGPipeline, history_store: ChatHistoryStore):
        self._rag = rag_pipeline
        self._history = history_store

    def handle_chat(self, question: str, session_id: Optional[str]) -> dict:
        session_id = session_id or uuid.uuid4().hex
        history = self._history.get(session_id)

        answer, source_docs = self._rag.ask(question, history)
        self._history.append(session_id, question, answer)

        sources: List[dict] = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page"),
                "content": doc.page_content[:300].strip(),
            }
            for doc in source_docs
        ]

        logger.info("Answered question for session %s with %d sources", session_id, len(sources))

        return {"session_id": session_id, "answer": answer, "sources": sources}
