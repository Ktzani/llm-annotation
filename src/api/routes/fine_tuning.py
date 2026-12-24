import uuid
from datetime import datetime

from fastapi import APIRouter
from loguru import logger

from src.api.core.state import fine_tuning_jobs, job_queue
from src.api.schemas.fine_tuning.fine_tuning import FineTuningRequest, FineTuningStatus
from src.api.services.queued_jobs import QueuedJobs

router = APIRouter(prefix="/fine-tuning", tags=["Fine-Tuning"])

jobs = QueuedJobs("fine-tuning", fine_tuning_jobs, job_queue)


@router.post("/", response_model=FineTuningStatus)
async def create_fine_tuning_job(config: FineTuningRequest):
    """Enqueues a fine-tuning job (the worker runs the queued jobs one at a time)."""
    job_id = str(uuid.uuid4())
    status = FineTuningStatus(job_id=job_id, status="queued", created_at=datetime.now())
    label = f"{config.dataset.dataset_name}/{config.run_name or config.model_name} (seed {config.hyperparams.seed})"
    if config.resume_from:
        label += f" ← resume_from {config.resume_from}"

    queued = jobs.enqueue(job_id, status, config, label)
    logger.info(f"Job de fine-tuning {job_id} enfileirado: {label}")
    return queued


@router.get("/{job_id}", response_model=FineTuningStatus)
async def get_fine_tuning_job(job_id: str):
    """Returns the status and results of a fine-tuning job."""
    return jobs.get(job_id)


@router.get("/")
async def list_fine_tuning_jobs():
    """Lists all fine-tuning jobs."""
    ft_jobs = jobs.list()
    return {"total": len(ft_jobs), "jobs": ft_jobs}


@router.delete("/{job_id}")
async def delete_fine_tuning_job(job_id: str):
    """Removes a job from the history (use /cancel first if it is queued or running)."""
    jobs.delete(job_id)
    return {"message": "Job removido com sucesso"}


@router.post("/{job_id}/cancel")
async def cancel_fine_tuning_job(job_id: str):
    """Cancels the fine-tuning: if queued, leaves the queue; if running, kills the training (and the folds), freeing the GPU."""
    return {"message": jobs.cancel(job_id)}
