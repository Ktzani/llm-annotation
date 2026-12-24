"""
Job Worker - Runs the queued jobs one at a time, outside the API process
"""

import asyncio
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Awaitable, Callable, Dict, Optional, Type

from loguru import logger
from pydantic import BaseModel
from redis.exceptions import ConnectionError as RedisConnectionError

from src.api.core.job_queue import JobQueue
from src.api.core.job_store import JobStore
from src.api.core.ollama_vram import OllamaVram
from src.api.core.state import ACTIVE_STATUSES


@dataclass(frozen=True)
class JobKind:
    """How the worker runs a job type"""
    store: JobStore
    request_model: Type[BaseModel]
    run: Callable[[str, BaseModel], Awaitable[None]]
    needs_free_gpu: bool = False  # Unloads Ollama first (the job uses the whole VRAM)


class WorkerLease:
    """
    Ensures a single worker per queue (one annotation or one fine-tuning at a time, never two jobs together)
    Ownership is renewed by a thread, independent of the event loop: a job that holds the loop does not lose it
    """

    def __init__(self, queue: JobQueue, ttl: int = 30):
        self._queue = queue
        self._ttl = ttl
        self._token = uuid.uuid4().hex
        self._stop = threading.Event()

    async def acquire(self) -> None:
        """Waits for the other worker (if any) to stop or for its ownership to expire"""
        while True:
            try:
                if self._queue.claim_worker(self._token, self._ttl):
                    break
                logger.warning(f"Outro worker já consome a fila; nova tentativa em {self._ttl} s")
            except RedisConnectionError as e:
                logger.error(f"Redis indisponível ({e}); nova tentativa em {self._ttl} s")
            await asyncio.sleep(self._ttl)
        threading.Thread(target=self._renew, daemon=True, name="worker-lease").start()

    def release(self) -> None:
        self._stop.set()
        self._queue.release_worker(self._token)

    def _renew(self) -> None:
        while not self._stop.wait(self._ttl / 3):
            try:
                if not self._queue.renew_worker(self._token, self._ttl):
                    logger.error("Posse da fila perdida (outro worker assumiu)")
            except RedisConnectionError as e:
                logger.error(f"Redis indisponível ao renovar a posse da fila: {e}")


class JobWorker:
    """
    Consumes the Redis queue: one job at a time
    Responsibilities: run the job, relay the cancellation requested by the API
    and mark as interrupted the job that was running when the worker died
    """

    POLL_SECONDS = 2

    def __init__(self, queue: JobQueue, kinds: Dict[str, JobKind], ollama: Optional[OllamaVram] = None,
                 lease: Optional[WorkerLease] = None):
        self._queue = queue
        self._kinds = kinds
        self._ollama = ollama
        self._lease = lease or WorkerLease(queue)

    async def run(self) -> None:
        await self._lease.acquire()
        try:
            self._recover()
            logger.info("Worker pronto: aguardando jobs na fila")
            await self._consume()
        finally:
            self._lease.release()

    async def _consume(self) -> None:
        while True:
            try:
                job_id = await asyncio.to_thread(self._queue.pop, self.POLL_SECONDS)
            except RedisConnectionError as e:
                logger.error(f"Redis indisponível ({e}); tentando de novo em 5 s")
                await asyncio.sleep(5)
                continue
            if job_id:
                try:
                    await self.execute(job_id)
                except Exception as e:  # A failing job does not bring down the worker
                    logger.exception(f"Erro ao executar o job {job_id}: {e}")

    async def execute(self, job_id: str) -> None:
        kind = self._kinds.get(self._queue.job(job_id).get("kind"))
        if kind is None:
            logger.error(f"Job {job_id} sem tipo conhecido: descartado")
            self._queue.finish(job_id)
            return

        try:
            if self._queue.cancel_requested(job_id):
                kind.store.update(job_id, status="cancelled", completed_at=datetime.now(), message="Cancelado antes de iniciar")
                return

            logger.info(f"Iniciando job {job_id}: {self._queue.job(job_id).get('label')}")
            if kind.needs_free_gpu and self._ollama:
                await asyncio.to_thread(self._ollama.release)

            request = kind.request_model.model_validate_json(self._queue.job(job_id)["request"])
            await self._supervise(job_id, asyncio.create_task(kind.run(job_id, request), name=job_id))
        except Exception as e:
            logger.exception(f"Job {job_id} falhou antes de rodar: {e}")
            kind.store.update(job_id, status="failed", completed_at=datetime.now(), message=f"Erro: {e}")
        finally:
            self._queue.finish(job_id)

    async def _supervise(self, job_id: str, task: asyncio.Task) -> None:
        """Waits for the job while relaying cancellation; if the worker itself is shut down, cancels the job before exiting"""
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=self.POLL_SECONDS)
                if self._queue.cancel_requested(job_id):
                    self._cancel_once(task)
        except asyncio.CancelledError:
            self._cancel_once(task)
            await asyncio.gather(task, return_exceptions=True)  # Lets the job kill its processes
            raise
        await asyncio.gather(task, return_exceptions=True)

    @staticmethod
    def _cancel_once(task: asyncio.Task) -> None:
        """A single cancellation, so the job cleanup is not interrupted"""
        if not task.done() and not task.cancelling():
            task.cancel()

    def _recover(self) -> None:
        """Job left as 'running' (worker killed with kill -9 or pod crash) becomes failed"""
        for job_id in self._queue.current():
            kind = self._kinds.get(self._queue.job(job_id).get("kind"))
            job = kind.store.get(job_id) if kind else None
            if job and job.status in ACTIVE_STATUSES:
                kind.store.update(
                    job_id,
                    status="failed",
                    completed_at=datetime.now(),
                    message="Interrompido: o worker foi encerrado durante a execução. Reenvie o job "
                            "(fine-tuning: com resume_from para aproveitar os checkpoints)",
                )
                logger.warning(f"Job {job_id} interrompido na execução anterior do worker: marcado como failed")
            self._queue.finish(job_id)
