"""GET /health — liveness/readiness probe for orchestrators and the frontend."""

from fastapi import APIRouter, Request

from app.models.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    vsm = request.app.state.vector_store_manager
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        vector_store_ready=vsm.is_ready,
    )
