import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.dependencies import get_rag_service
from app.models.schemas import QARequest, QAResponse
from app.services.rag import RAGService
from app.services.resilience import CircuitOpenError

router = APIRouter(tags=["qa"])


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/qa", response_model=QAResponse)
async def ask(
    request: QARequest,
    rag: RAGService = Depends(get_rag_service),
) -> QAResponse:
    # RAGService is synchronous (embedding/search/LLM); run off the event loop.
    try:
        result = await asyncio.to_thread(
            rag.answer, request.question, request.session_id
        )
    except CircuitOpenError:
        raise HTTPException(
            status_code=503,
            detail="LLM/embedding service temporarily unavailable (circuit open)",
        )
    except Exception:
        # Upstream provider failed even after retries; degrade gracefully.
        raise HTTPException(status_code=503, detail="upstream provider error")
    return QAResponse(**result)


@router.post("/qa/stream")
async def ask_stream(
    request: QARequest,
    rag: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    # Starlette iterates a sync generator in a threadpool, so the blocking
    # embedding/LLM calls do not block the event loop.
    def event_stream():
        try:
            for event in rag.answer_stream(request.question, request.session_id):
                yield _sse(event)
        except CircuitOpenError:
            yield _sse({"error": "circuit open"})
        except Exception:
            yield _sse({"error": "upstream provider error"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
