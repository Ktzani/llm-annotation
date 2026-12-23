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

# Mesmo registro da anotação: status, listagem, remoção e cancelamento pelas rotas /annotation
jobs = QueuedJobs("binary-annotation", annotation_jobs, job_queue)


@router.post("/", response_model=AnnotationStatus)
async def create_binary_annotation(config: BinaryAnnotationRequest):
    """
    Enfileira uma nova anotação binária (uma pergunta sim/não por classe).

    Entra na mesma fila dos outros jobs de GPU (um por vez); status, listagem, remoção
    e cancelamento seguem pelas rotas /annotation/{annotation_id}.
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
    Aplica o consenso existente sobre uma anotação binária já feita (corpo do POST /consensus, sem `categories`).

    `specific_date` é a data da execução em `<results_dir>/<dataset>/binary/` (ou 'latest').
    Além dos artefatos do /consensus, gera `binary_labels.csv`: o consenso como planilha texto × classe.
    O status segue pela rota /consensus/{job_id}. Roda na própria API, fora da fila, como o /consensus.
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
