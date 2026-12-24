"""
Queued Jobs - API operations on the jobs that go through the queue (annotation and fine-tuning)
"""

from datetime import datetime
from typing import List

from fastapi import HTTPException
from pydantic import BaseModel

from src.api.core.job_queue import JobQueue
from src.api.core.job_store import JobStore
from src.api.core.state import ACTIVE_STATUSES


class QueuedJobs:
    """
    Creates, queries, cancels and removes the jobs of one type; the worker is the one that runs them
    """

    def __init__(self, kind: str, store: JobStore, queue: JobQueue):
        self._kind = kind
        self._store = store
        self._queue = queue

    def enqueue(self, job_id: str, status: BaseModel, request: BaseModel, label: str) -> BaseModel:
        """Writes the status (queued) before enqueuing, so the worker never picks up a job without status"""
        self._store.create(status)
        self._queue.push(self._kind, job_id, request, label)
        return self.get(job_id)

    def get(self, job_id: str) -> BaseModel:
        job = self._store.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job não encontrado")
        return self._with_position(job_id, job)

    def list(self) -> List[BaseModel]:
        return [self.get(self._id(job)) for job in self._store.list()]

    def cancel(self, job_id: str) -> str:
        """Queued: leaves the queue right away. Running: the worker stops the job within ~2 s"""
        if self.get(job_id).status not in ACTIVE_STATUSES:
            raise HTTPException(status_code=400, detail="Job não está na fila nem em execução")

        if self._queue.remove(job_id):
            self._store.update(job_id, status="cancelled", completed_at=datetime.now(), message="Cancelado antes de iniciar")
            return "Job removido da fila"

        self._queue.request_cancel(job_id)
        self._store.update(job_id, status="cancelling", message="Cancelamento solicitado")
        return "Cancelamento solicitado"

    def delete(self, job_id: str) -> None:
        if self.get(job_id).status in ACTIVE_STATUSES:
            raise HTTPException(status_code=409, detail="Job na fila ou em execução: cancele antes de remover")
        self._store.delete(job_id)
        self._queue.forget(job_id)

    def _id(self, job: BaseModel) -> str:
        return getattr(job, "annotation_id", None) or job.job_id

    def _with_position(self, job_id: str, job: BaseModel) -> BaseModel:
        """Message for a queued job: current position and a warning if the worker is stopped"""
        if job.status != "queued":
            return job
        queued = self._queue.queued()
        message = f"Na fila (posição {queued.index(job_id) + 1} de {len(queued)})" if job_id in queued else "Iniciando..."
        if not self._queue.worker_alive():
            message += " — worker parado: suba com `python -m src.api.worker`"
        return job.model_copy(update={"message": message})
