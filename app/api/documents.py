from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.config import settings
from app.dependencies import get_job_manager
from app.models.schemas import (
    ChunkPreview,
    ChunkPreviewResponse,
    JobResponse,
    UploadResponse,
)
from app.services.chunking import chunk_document
from app.services.jobs import JobManager

router = APIRouter(tags=["documents"])


async def _read_txt(file: UploadFile) -> str:
    if not (file.filename or "").endswith(".txt"):
        raise HTTPException(status_code=400, detail="only .txt files are supported")
    try:
        return (await file.read()).decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="file must be UTF-8 encoded")


@router.post("/documents", response_model=UploadResponse, status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    jobs: JobManager = Depends(get_job_manager),
) -> UploadResponse:
    text = await _read_txt(file)
    job = jobs.submit(text, doc_id=file.filename)
    return UploadResponse(job_id=job.id, status=job.status.value)


@router.post("/documents/preview", response_model=ChunkPreviewResponse)
async def preview_chunks(file: UploadFile = File(...)) -> ChunkPreviewResponse:
    """Show how a document would be split (structure-aware chunking) without
    embedding or storing anything — for inspecting the chunking strategy."""
    text = await _read_txt(file)
    chunks = chunk_document(text, settings.chunk_size, settings.chunk_overlap)
    return ChunkPreviewResponse(
        chunk_count=len(chunks),
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        chunks=[
            ChunkPreview(
                index=i, section=c.section or None, length=len(c.text), text=c.text
            )
            for i, c in enumerate(chunks)
        ],
    )


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job_status(
    job_id: str,
    jobs: JobManager = Depends(get_job_manager),
) -> JobResponse:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return JobResponse(
        job_id=job.id,
        status=job.status.value,
        doc_id=job.doc_id,
        chunk_count=job.chunk_count,
        error=job.error,
    )
