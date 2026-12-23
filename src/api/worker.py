"""
Worker da fila de jobs: executa as anotações e fine-tunings enfileirados pela API, um por vez

Uso (com o Redis de pé, ao lado da API):
    python -m src.api.worker

Roda separado da API: o --reload do uvicorn (ex.: após um git pull) não interrompe o job em execução.
"""

import asyncio
import signal
import sys

from loguru import logger

from src.api.core.config import setup_logger
from src.api.core.job_worker import JobKind, JobWorker
from src.api.core.ollama_vram import OllamaVram
from src.api.core.state import annotation_jobs, fine_tuning_jobs, job_queue
from src.api.schemas.annotation_experiment.experiment import AnnotationRequest
from src.api.schemas.binary_annotation_experiment.experiment import BinaryAnnotationRequest
from src.api.schemas.fine_tuning.fine_tuning import FineTuningRequest
from src.api.services.annotation_runner import run_annotation_background
from src.api.services.binary_annotation_runner import run_binary_annotation_background
from src.api.services.fine_tuning_runner import run_fine_tuning_background
from src.config.llms import PROVIDER_CONFIGS

KINDS = {
    "annotation": JobKind(annotation_jobs, AnnotationRequest, run_annotation_background),
    "binary-annotation": JobKind(annotation_jobs, BinaryAnnotationRequest, run_binary_annotation_background),
    "fine-tuning": JobKind(fine_tuning_jobs, FineTuningRequest, run_fine_tuning_background, needs_free_gpu=True),
}


async def main() -> None:
    # SIGTERM/SIGHUP (kill, tmux kill-session) cancelam o job em execução antes de sair, como o Ctrl+C
    if sys.platform != "win32":
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            loop.add_signal_handler(sig, task.cancel)

    worker = JobWorker(job_queue, KINDS, OllamaVram(PROVIDER_CONFIGS["ollama"]["base_url"]))
    try:
        await worker.run()
    except asyncio.CancelledError:
        logger.warning("Worker encerrado")


if __name__ == "__main__":
    setup_logger()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
