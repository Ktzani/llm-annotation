from fastapi import APIRouter

from src.api.core.state import job_queue

router = APIRouter(prefix="/queue", tags=["Queue"])


def _entry(job_id: str) -> dict:
    job = job_queue.job(job_id)
    return {"job_id": job_id, "kind": job.get("kind"), "label": job.get("label")}


@router.get("/")
async def get_queue():
    """Running job, ordered queue and whether the worker is up; active = 0 when there is nothing left to do"""
    current = [_entry(job_id) for job_id in job_queue.current()]
    queued = [{"position": i, **_entry(job_id)} for i, job_id in enumerate(job_queue.queued(), start=1)]
    return {
        "worker_alive": job_queue.worker_alive(),
        "active": len(current) + len(queued),
        "running": current[0] if current else None,
        "queued": queued,
    }
