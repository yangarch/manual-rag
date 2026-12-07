import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api import documents, qa, sessions
from app.config import settings
from app.dependencies import build_container

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@asynccontextmanager
async def lifespan(app: FastAPI):
    for path in (settings.milvus_uri, settings.sqlite_path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    container = build_container(settings)
    container.job_manager.start()
    app.state.container = container
    try:
        yield
    finally:
        await container.job_manager.stop()


app = FastAPI(title="Manual RAG API", version="0.1.0", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(qa.router)
app.include_router(sessions.router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(os.path.join(_STATIC_DIR, "index.html"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "llm_provider": settings.llm_provider}
