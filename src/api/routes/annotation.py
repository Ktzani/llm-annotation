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
    """Enqueues a new annotation (the worker runs the queued jobs one at a time)"""
    annotation_id = str(uuid.uuid4())
    status = AnnotationStatus(annotation_id=annotation_id, status="queued", created_at=datetime.now())
    label = f"{config.dataset_name} ({', '.join(config.models)})"

    queued = jobs.enqueue(annotation_id, status, config, label)
    logger.info(f"Anotação {annotation_id} enfileirada: {label}")
    return queued


@router.get("/{annotation_id}", response_model=AnnotationStatus)
async def get_annotation(annotation_id: str):
    """Gets the status of an annotation"""
    return jobs.get(annotation_id)


@router.get("/")
async def list_annotations():
    """Lists all annotations"""
    annotations = jobs.list()
    return {"total": len(annotations), "annotations": annotations}


@router.delete("/{annotation_id}")
async def delete_annotation(annotation_id: str):
    """Removes an annotation from the history"""
    jobs.delete(annotation_id)
    return {"message": "Anotação removida com sucesso"}


@router.post("/{annotation_id}/cancel")
async def cancel_annotation(annotation_id: str):
    """Cancels the annotation: if queued, leaves the queue; if running, stops the models and saves what was already annotated"""
    return {"message": jobs.cancel(annotation_id)}
