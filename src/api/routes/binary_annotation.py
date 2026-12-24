from fastapi import APIRouter, BackgroundTasks
import uuid
from datetime import datetime

from src.api.core.state import annotation_jobs, consensus_jobs, job_queue
from src.api.schemas.annotation_experiment.experiment import AnnotationStatus
from src.api.schemas.binary_annotation_experiment.experiment import BinaryAnnotationRequest
from src.api.schemas.consensus.consensus import ConsensusStatus
from src.api.schemas.consensus.binary_consensus import BinaryConsensusRequest
from src.api.services.binary_consensus_runner import run_binary_consensus_background
from src.api.services.queued_jobs import QueuedJobs

from loguru import logger

router = APIRouter(prefix="/binary-annotation", tags=["Annotation"])

# Same registry as the annotation: status, listing, removal and cancellation via the /annotation routes
jobs = QueuedJobs("binary-annotation", annotation_jobs, job_queue)


@router.post("/", response_model=AnnotationStatus)
async def create_binary_annotation(config: BinaryAnnotationRequest):
    """
    Enqueues a new binary annotation (one yes/no question per class).

    Goes into the same queue as the other GPU jobs (one at a time); status, listing, removal
    and cancellation go through the /annotation/{annotation_id} routes.
    """
    annotation_id = str(uuid.uuid4())
    status = AnnotationStatus(annotation_id=annotation_id, status="queued", created_at=datetime.now())
    label = f"{config.dataset_name} binária ({', '.join(config.models)})"

    queued = jobs.enqueue(annotation_id, status, config, label)
    logger.info(f"Anotação binária {annotation_id} enfileirada: {label}")
    return queued

@router.post("/consensus", response_model=ConsensusStatus)
async def create_binary_consensus_job(
    config: BinaryConsensusRequest,
    background_tasks: BackgroundTasks,
):
    """
    Applies the existing consensus to a finished binary annotation (POST /consensus body, without `categories`).

    `specific_date` is the run date in `<results_dir>/<dataset>/binary/` (or 'latest').
    Besides the /consensus artifacts, generates `binary_labels.csv`: the consensus as a text × class spreadsheet.
    Status goes through the /consensus/{job_id} route. Runs in the API itself, outside the queue, like /consensus.
    """
    job_id = str(uuid.uuid4())

    job_status = ConsensusStatus(
        job_id=job_id,
        status="pending",
        created_at=datetime.now(),
    )

    consensus_jobs[job_id] = job_status

    background_tasks.add_task(run_binary_consensus_background, job_id, config)

    logger.info(f"Job de consenso binário {job_id} criado e agendado")
    return job_status
