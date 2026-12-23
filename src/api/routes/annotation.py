import uuid
from datetime import datetime

from fastapi import APIRouter
from loguru import logger

from src.api.core.state import annotation_jobs, job_queue
from src.api.schemas.annotation_experiment.experiment import AnnotationRequest, AnnotationStatus
from src.api.services.queued_jobs import QueuedJobs

router = APIRouter(prefix="/annotation", tags=["Annotation"])

jobs = QueuedJobs("annotation", annotation_jobs, job_queue)


@router.post("/", response_model=AnnotationStatus)
async def create_annotation(config: AnnotationRequest):
    """Enfileira uma nova anotação (o worker executa os jobs da fila um por vez)"""
    annotation_id = str(uuid.uuid4())
    status = AnnotationStatus(annotation_id=annotation_id, status="queued", created_at=datetime.now())
    label = f"{config.dataset_name} ({', '.join(config.models)})"

    queued = jobs.enqueue(annotation_id, status, config, label)
    logger.info(f"Anotação {annotation_id} enfileirada: {label}")
    return queued


@router.get("/{annotation_id}", response_model=AnnotationStatus)
async def get_annotation(annotation_id: str):
    """Obtém o status de uma anotação"""
    return jobs.get(annotation_id)


@router.get("/")
async def list_annotations():
    """Lista todas as anotações"""
    annotations = jobs.list()
    return {"total": len(annotations), "annotations": annotations}


@router.delete("/{annotation_id}")
async def delete_annotation(annotation_id: str):
    """Remove uma anotação do histórico"""
    jobs.delete(annotation_id)
    return {"message": "Anotação removida com sucesso"}


@router.post("/{annotation_id}/cancel")
async def cancel_annotation(annotation_id: str):
    """Cancela a anotação: na fila, sai dela; em execução, interrompe os modelos e salva o que já foi anotado"""
    return {"message": jobs.cancel(annotation_id)}
