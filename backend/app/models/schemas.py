"""
Pydantic schemas defining the request/response contracts for the API.

Keeping these separate from internal data structures (e.g. LangChain
Document objects) decouples the public API shape from internal
implementation details.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    document_id: str = Field(..., description="Unique ID assigned to the indexed document")
    filename: str = Field(..., description="Original filename of the uploaded PDF")
    pages: int = Field(..., description="Number of pages extracted from the PDF")
    chunks: int = Field(..., description="Number of text chunks created and embedded")
    message: str = Field(..., description="Human-readable status message")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")
    session_id: Optional[str] = Field(
        default=None,
        description="Existing chat session ID. Omit on the first message to start a new session.",
    )


class SourceDocument(BaseModel):
    source: str = Field(..., description="Filename of the document this chunk came from")
    page: Optional[int] = Field(default=None, description="Zero-indexed page number")
    content: str = Field(..., description="Snippet of the retrieved chunk used as evidence")


class ChatResponse(BaseModel):
    session_id: str = Field(..., description="Session ID to reuse for follow-up questions")
    answer: str = Field(..., description="Generated answer")
    sources: List[SourceDocument] = Field(default_factory=list, description="Cited source chunks")


class HealthResponse(BaseModel):
    status: str
    app_name: str
    vector_store_ready: bool
