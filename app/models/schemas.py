from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    job_id: str
    status: str


class JobResponse(BaseModel):
    job_id: str
    status: str
    doc_id: str
    chunk_count: int
    error: str | None = None


class QARequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None


class Source(BaseModel):
    doc_id: str
    chunk_index: int
    section: str | None = None
    score: float


class QAResponse(BaseModel):
    answer: str
    sources: list[Source]
    cached: bool
    cache_type: str | None = None  # "exact" | "semantic" | None
    cache_similarity: float | None = None  # set only for a semantic hit


class ChunkPreview(BaseModel):
    index: int
    section: str | None = None
    length: int
    text: str


class ChunkPreviewResponse(BaseModel):
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    chunks: list[ChunkPreview]


class HistoryMessage(BaseModel):
    role: str
    content: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
