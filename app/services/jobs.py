import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    completed = "completed"
    failed = "failed"


@dataclass
class Job:
    id: str
    doc_id: str
    status: JobStatus = JobStatus.queued
    chunk_count: int = 0
    error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# (text, doc_id) -> number of chunks stored
ProcessorFn = Callable[[str, str], int]


class JobManager:
    """In-memory async job queue with a single background worker.

    `submit` returns immediately with a job record; the worker drains the queue
    and runs the (blocking) processor in a thread so the event loop stays free.
    A real deployment would swap this for a broker (Celery/RQ) without touching
    the API layer.
    """

    def __init__(self, processor: ProcessorFn) -> None:
        self._processor = processor
        self._jobs: dict[str, Job] = {}
        self._payloads: dict[str, tuple[str, str]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None

    def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    def submit(self, text: str, doc_id: str) -> Job:
        job = Job(id=uuid.uuid4().hex, doc_id=doc_id)
        self._jobs[job.id] = job
        self._payloads[job.id] = (text, doc_id)
        self._queue.put_nowait(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    async def _worker(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run(job_id)
            finally:
                self._queue.task_done()

    async def _run(self, job_id: str) -> None:
        job = self._jobs[job_id]
        text, doc_id = self._payloads.pop(job_id)
        self._update(job, JobStatus.processing)
        try:
            job.chunk_count = await asyncio.to_thread(self._processor, text, doc_id)
            self._update(job, JobStatus.completed)
        except Exception as exc:  # report failure on the job rather than crashing the worker
            job.error = str(exc)
            self._update(job, JobStatus.failed)

    @staticmethod
    def _update(job: Job, status: JobStatus) -> None:
        job.status = status
        job.updated_at = datetime.now(timezone.utc)
