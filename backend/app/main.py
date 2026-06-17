"""
FastAPI application entrypoint.

Wires together configuration, logging, the core RAG components, and the
service layer, then exposes them via `app.state` so route handlers can
access them without global singletons or import-time side effects.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_chat, routes_health, routes_upload
from app.config import get_settings
from app.core.chat_memory import ChatHistoryStore
from app.core.embeddings import get_embeddings
from app.core.rag_pipeline import RAGPipeline
from app.core.vector_store import VectorStoreManager
from app.exceptions import register_exception_handlers
from app.logger import configure_logging, get_logger
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize singletons on startup; nothing special required on shutdown."""
    logger.info("Starting %s backend (env=%s)...", settings.app_name, settings.environment)

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.vector_store_dir.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings(settings)
    vector_store_manager = VectorStoreManager(embeddings, settings.vector_store_dir)
    rag_pipeline = RAGPipeline(vector_store_manager, settings)
    history_store = ChatHistoryStore()

    app.state.settings = settings
    app.state.vector_store_manager = vector_store_manager
    app.state.document_service = DocumentService(vector_store_manager, settings)
    app.state.chat_service = ChatService(rag_pipeline, history_store)

    logger.info(
        "%s backend ready. vector_store_ready=%s",
        settings.app_name,
        vector_store_manager.is_ready,
    )
    yield
    logger.info("Shutting down %s backend...", settings.app_name)


def create_app() -> FastAPI:
    application = FastAPI(
        title="DocuMind API",
        description="Chat with your PDF documents using Retrieval-Augmented Generation.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    application.include_router(routes_health.router)
    application.include_router(routes_upload.router)
    application.include_router(routes_chat.router)

    return application


app = create_app()
