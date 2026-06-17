"""
Document ingestion service.

Owns the full upload-to-index pipeline:
1. Persist the raw PDF bytes to disk under a unique, collision-safe name.
2. Extract text per-page using PyPDFLoader (built on pypdf).
3. Split pages into overlapping chunks using LangChain's text splitter.
4. Tag each chunk with document_id / source / page metadata (used later
   for source citations).
5. Embed and add the chunks to the FAISS vector store.
"""

import uuid
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.core.vector_store import VectorStoreManager
from app.exceptions import DocumentProcessingError
from app.logger import get_logger

logger = get_logger(__name__)


class DocumentService:
    def __init__(self, vector_store_manager: VectorStoreManager, settings: Settings):
        self._vsm = vector_store_manager
        self._settings = settings
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def process_pdf(self, file_bytes: bytes, original_filename: str) -> dict:
        """Persist, parse, chunk, embed, and index a single PDF. Returns ingestion stats."""
        document_id = uuid.uuid4().hex
        safe_path: Path = self._settings.upload_dir / f"{document_id}_{original_filename}"

        try:
            safe_path.write_bytes(file_bytes)
        except OSError as exc:
            raise DocumentProcessingError(f"Could not save uploaded file: {exc}") from exc

        try:
            loader = PyPDFLoader(str(safe_path))
            pages = loader.load()
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to extract text from PDF: {exc}") from exc

        if not pages or not any(page.page_content.strip() for page in pages):
            raise DocumentProcessingError(
                "No extractable text found in this PDF. It may be a scanned or "
                "image-only document that requires OCR."
            )

        chunks = self._splitter.split_documents(pages)
        for chunk in chunks:
            chunk.metadata["document_id"] = document_id
            chunk.metadata["source"] = original_filename
            # `page` metadata is already set by PyPDFLoader (0-indexed).

        self._vsm.add_documents(chunks)
        logger.info(
            "Indexed document '%s' (id=%s): %d pages, %d chunks",
            original_filename,
            document_id,
            len(pages),
            len(chunks),
        )

        return {
            "document_id": document_id,
            "filename": original_filename,
            "pages": len(pages),
            "chunks": len(chunks),
        }
