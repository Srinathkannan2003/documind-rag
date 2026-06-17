"""
Per-session chat history store.

This is an in-memory implementation, which is sufficient for a single
backend instance / demo deployments. For multi-instance production
deployments, swap this for a Redis- or database-backed implementation
behind the same interface (get / append / clear).
"""

from typing import Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.logger import get_logger

logger = get_logger(__name__)


class ChatHistoryStore:
    """Keeps a bounded rolling window of chat turns per session_id."""

    def __init__(self, max_turns: int = 10):
        self._sessions: Dict[str, List[BaseMessage]] = {}
        self._max_turns = max_turns

    def get(self, session_id: str) -> List[BaseMessage]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, question: str, answer: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))

        max_messages = self._max_turns * 2
        if len(history) > max_messages:
            self._sessions[session_id] = history[-max_messages:]

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        logger.info("Cleared chat history for session %s", session_id)
