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
    """Enfileira um job de fine-tuning (o worker executa os jobs da fila um por vez)."""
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
    """Retorna o status e resultados de um job de fine-tuning."""
    return jobs.get(job_id)


@router.get("/")
async def list_fine_tuning_jobs():
    """Lista todos os jobs de fine-tuning."""
    ft_jobs = jobs.list()
    return {"total": len(ft_jobs), "jobs": ft_jobs}


@router.delete("/{job_id}")
async def delete_fine_tuning_job(job_id: str):
    """Remove um job do histórico (use /cancel antes se estiver na fila ou rodando)."""
    jobs.delete(job_id)
    return {"message": "Job removido com sucesso"}


@router.post("/{job_id}/cancel")
async def cancel_fine_tuning_job(job_id: str):
    """Cancela o fine-tuning: na fila, sai dela; em execução, mata o treino (e os folds), liberando a GPU."""
    return {"message": jobs.cancel(job_id)}
