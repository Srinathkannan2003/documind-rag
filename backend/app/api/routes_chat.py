"""POST /chat — ask a question over the indexed documents with chat history."""

from fastapi import APIRouter, Request

from app.models.schemas import ChatRequest, ChatResponse, SourceDocument

router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse, summary="Chat with your documents")
async def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    chat_service = request.app.state.chat_service
    result = chat_service.handle_chat(payload.question, payload.session_id)

    sources = [SourceDocument(**source) for source in result["sources"]]
    return ChatResponse(
        session_id=result["session_id"],
        answer=result["answer"],
        sources=sources,
    )
