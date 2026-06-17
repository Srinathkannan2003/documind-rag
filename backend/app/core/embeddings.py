"""
Embeddings factory.

Isolating embedding-model construction here means the rest of the codebase
depends only on the LangChain `Embeddings` interface, not on Gemini
specifically — swapping providers later only touches this file.
"""

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    """Build the Gemini embeddings client used for both indexing and retrieval."""
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.gemini_api_key,
    )
