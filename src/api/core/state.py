import os
from typing import Dict

from redis import Redis

from src.api.core.job_queue import JobQueue
from src.api.core.job_store import JobStore
from src.api.schemas.annotation_experiment.experiment import AnnotationStatus
from src.api.schemas.consensus.consensus import ConsensusStatus
from src.api.schemas.fine_tuning.fine_tuning import FineTuningStatus

# Conexão preguiçosa: só abre no primeiro comando (importar este módulo não exige o Redis de pé)
redis_client = Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True)

# Jobs de GPU: status no Redis e execução um por vez pelo worker (python -m src.api.worker)
annotation_jobs = JobStore(redis_client, "annotation", AnnotationStatus, "annotation_id")
fine_tuning_jobs = JobStore(redis_client, "fine-tuning", FineTuningStatus, "job_id")
job_queue = JobQueue(redis_client)

# Consenso (CPU, rápido): roda na própria API, fora da fila
consensus_jobs: Dict[str, ConsensusStatus] = {}

ACTIVE_STATUSES = {"queued", "running", "cancelling"}
