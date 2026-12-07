import asyncio

from app.services.jobs import JobManager, JobStatus


async def _wait_for(manager: JobManager, job_id: str, timeout: float = 2.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        job = manager.get(job_id)
        if job and job.status in (JobStatus.completed, JobStatus.failed):
            return job
        await asyncio.sleep(0.01)
    raise AssertionError("job did not finish in time")


async def test_submit_returns_queued_job():
    manager = JobManager(processor=lambda text, doc_id: 0)
    job = manager.submit("text", "doc.txt")
    assert job.status is JobStatus.queued
    assert manager.get(job.id) is job


async def test_worker_completes_job_with_chunk_count():
    manager = JobManager(processor=lambda text, doc_id: len(text.split()))
    manager.start()
    try:
        job = manager.submit("one two three", "doc.txt")
        finished = await _wait_for(manager, job.id)
        assert finished.status is JobStatus.completed
        assert finished.chunk_count == 3
        assert finished.error is None
    finally:
        await manager.stop()


async def test_worker_marks_job_failed_on_error():
    def boom(text, doc_id):
        raise RuntimeError("processing failed")

    manager = JobManager(processor=boom)
    manager.start()
    try:
        job = manager.submit("text", "doc.txt")
        finished = await _wait_for(manager, job.id)
        assert finished.status is JobStatus.failed
        assert "processing failed" in finished.error
    finally:
        await manager.stop()
