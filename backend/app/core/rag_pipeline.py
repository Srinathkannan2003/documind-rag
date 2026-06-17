"""
Retrieval-Augmented Generation pipeline.

Built directly on LangChain Core's Runnable / LCEL primitives (prompts,
chat models, output parsers) rather than the higher-level `langchain.chains`
helpers. Those primitives are the stable foundation LangChain itself is
built on, which keeps this module resilient to churn in the higher-level
chain APIs.

Flow:
1. If there is prior chat history, ask Gemini to rewrite a possibly
   context-dependent follow-up question (e.g. "What about its conclusion?")
   into a standalone question. Skipped on the first turn for efficiency.
2. Retrieve the top-k matching chunks from FAISS for the standalone question.
3. "Stuff" those chunks into a QA prompt and ask Gemini for the final,
   grounded answer.
4. Return the answer plus the retrieved chunks (used for source citations).
"""

from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings
from app.core.vector_store import VectorStoreManager
from app.exceptions import RAGPipelineError, VectorStoreNotReadyError
from app.logger import get_logger

logger = get_logger(__name__)

_CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question which might reference "
    "context in the chat history, formulate a standalone question that can be "
    "understood without the chat history. Do NOT answer the question — only "
    "reformulate it if needed, otherwise return it unchanged. Return only the "
    "question, with no preamble."
)

_QA_SYSTEM_PROMPT = (
    "You are DocuMind, an assistant that answers questions strictly using the "
    "provided document context below. Use ONLY this context to answer.\n"
    "If the answer cannot be found in the context, clearly say you don't have "
    "enough information in the uploaded documents to answer — do not invent "
    "information. Be concise, accurate, and reference specific facts from the "
    "context where helpful.\n\n"
    "Context:\n{context}"
)


class RAGPipeline:
    """Builds and executes the Gemini + FAISS retrieval-augmented generation flow."""

    def __init__(self, vector_store_manager: VectorStoreManager, settings: Settings):
        self._vsm = vector_store_manager
        self._settings = settings
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.2,
        )

        contextualize_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _CONTEXTUALIZE_SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _QA_SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        # LCEL pipelines: prompt -> model -> string output.
        self._contextualize_chain = contextualize_prompt | self._llm | StrOutputParser()
        self._qa_chain = qa_prompt | self._llm | StrOutputParser()

    def _condense_question(self, question: str, chat_history: List[BaseMessage]) -> str:
        """Rewrite follow-up questions into standalone ones; skip on the first turn."""
        if not chat_history:
            return question
        return self._contextualize_chain.invoke({"input": question, "chat_history": chat_history})

    @staticmethod
    def _format_context(documents: List[Document]) -> str:
        return "\n\n---\n\n".join(doc.page_content for doc in documents)

    def ask(self, question: str, chat_history: List[BaseMessage]) -> Tuple[str, List[Document]]:
        """Run the RAG flow and return (answer, source_documents)."""
        if not self._vsm.is_ready:
            raise VectorStoreNotReadyError(
                "No documents have been indexed yet. Please upload a PDF before chatting."
            )

        try:
            retriever = self._vsm.as_retriever(k=self._settings.retriever_top_k)
            standalone_question = self._condense_question(question, chat_history)
            retrieved_docs = retriever.invoke(standalone_question)

            answer = self._qa_chain.invoke(
                {
                    "input": question,
                    "chat_history": chat_history,
                    "context": self._format_context(retrieved_docs),
                }
            )
        except VectorStoreNotReadyError:
            raise
        except Exception as exc:
            logger.exception("RAG pipeline failed while answering question")
            raise RAGPipelineError(f"Failed to generate an answer: {exc}") from exc

        return answer, retrieved_docs
