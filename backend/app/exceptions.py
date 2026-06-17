"""
Custom exception hierarchy for DocuMind, plus FastAPI exception handlers.

Using typed exceptions (instead of raising HTTPException everywhere) keeps
business logic in the core/services layer decoupled from FastAPI, while
still producing clean, consistent JSON error responses at the API boundary.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.logger import get_logger

logger = get_logger(__name__)


class DocuMindError(Exception):
    """Base class for all application-specific errors."""

    status_code: int = 500

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class InvalidFileError(DocuMindError):
    """Raised when an uploaded file fails validation (type, size, etc.)."""

    status_code = 400


class DocumentProcessingError(DocuMindError):
    """Raised when PDF parsing, chunking, or embedding fails."""

    status_code = 422


class VectorStoreNotReadyError(DocuMindError):
    """Raised when a chat request arrives before any document is indexed."""

    status_code = 409


class RAGPipelineError(DocuMindError):
    """Raised when the retrieval-augmented generation chain fails."""

    status_code = 502


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers so DocuMindError subclasses map to clean JSON responses."""

    @app.exception_handler(DocuMindError)
    async def handle_documind_error(request: Request, exc: DocuMindError) -> JSONResponse:
        logger.error("%s on %s: %s", exc.__class__.__name__, request.url.path, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "message": exc.message},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred. Please try again later.",
            },
        )
