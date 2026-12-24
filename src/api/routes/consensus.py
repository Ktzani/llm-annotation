import uuid
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger

from src.api.core.state import consensus_jobs
from src.api.schemas.consensus.consensus import ConsensusRequest, ConsensusStatus
from src.api.services.consensus_runner import run_consensus_background

router = APIRouter(prefix="/consensus", tags=["Consensus"])

@router.post("/", response_model=ConsensusStatus)
async def create_consensus_job(
    config: ConsensusRequest,
    background_tasks: BackgroundTasks,
):
    """
    Applies the consensus among LLMs to the annotations of an existing experiment.

    Equivalent to the `src/run_consensus.py` entry point, but run on the same
    server where the annotations were generated (avoids downloading `annotations.csv`,
    running locally and sending the artifacts back).

    Generates, in `<results_dir>/<dataset>/<date>/`:
        consensus/dataset_consenso.csv   Dataset with `resolved_annotation` (without problematic cases)
        consensus/problematic_cases.csv  Low-consensus cases
        summary/alta_confianca.csv       Score >= threshold
        summary/necessita_revisao.csv    Score < threshold
        summary/sumario_experimento.json Summary metrics
    """
    job_id = str(uuid.uuid4())

    job_status = ConsensusStatus(
        job_id=job_id,
        status="pending",
        created_at=datetime.now(),
    )

    consensus_jobs[job_id] = job_status

    background_tasks.add_task(run_consensus_background, job_id, config)

    logger.info(f"Job de consenso {job_id} criado e agendado")
    return job_status


@router.get("/{job_id}", response_model=ConsensusStatus)
async def get_consensus_job(job_id: str):
    """Returns the status and report of a consensus job."""
    if job_id not in consensus_jobs:
        raise HTTPException(status_code=404, detail="Job não encontrado")

    return consensus_jobs[job_id]


@router.get("/")
async def list_consensus_jobs():
    """Lists all consensus jobs."""
    return {
        "total": len(consensus_jobs),
        "jobs": list(consensus_jobs.values()),
    }


@router.delete("/{job_id}")
async def delete_consensus_job(job_id: str):
    """Removes a job from the history (does not cancel it if running)."""
    if job_id not in consensus_jobs:
        raise HTTPException(status_code=404, detail="Job não encontrado")

    del consensus_jobs[job_id]
    return {"message": "Job removido com sucesso"}
