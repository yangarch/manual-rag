from fastapi import APIRouter, Depends

from app.dependencies import get_session_store
from app.models.schemas import SessionHistoryResponse
from app.services.sessions import SessionStore

router = APIRouter(tags=["sessions"])


@router.get("/sessions/{session_id}/history", response_model=SessionHistoryResponse)
def get_session_history(
    session_id: str,
    store: SessionStore = Depends(get_session_store),
) -> SessionHistoryResponse:
    return SessionHistoryResponse(
        session_id=session_id, messages=store.list_messages(session_id)
    )
