"""POST /upload — validate, persist, and index a PDF document."""

from fastapi import APIRouter, File, Request, UploadFile

from app.exceptions import InvalidFileError
from app.logger import get_logger
from app.models.schemas import UploadResponse

logger = get_logger(__name__)
router = APIRouter(tags=["Upload"])

_ALLOWED_CONTENT_TYPE = "application/pdf"


@router.post("/upload", response_model=UploadResponse, summary="Upload and index a PDF")
async def upload_pdf(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    settings = request.app.state.settings

    if file.content_type != _ALLOWED_CONTENT_TYPE:
        raise InvalidFileError(
            f"Unsupported file type: '{file.content_type}'. Only PDF files are allowed."
        )

    file_bytes = await file.read()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise InvalidFileError(
            f"File too large ({size_mb:.2f} MB). Maximum allowed size is "
            f"{settings.max_file_size_mb} MB."
        )
    if size_mb == 0:
        raise InvalidFileError("Uploaded file is empty.")

    logger.info("Received upload: %s (%.2f MB)", file.filename, size_mb)

    document_service = request.app.state.document_service
    result = document_service.process_pdf(file_bytes, file.filename)

    return UploadResponse(
        document_id=result["document_id"],
        filename=result["filename"],
        pages=result["pages"],
        chunks=result["chunks"],
        message="Document processed and indexed successfully.",
    )
