"""
Job Queue - Fila única no Redis: a API enfileira os jobs de GPU e o worker executa um por vez
"""

from typing import Dict, List, Optional

from pydantic import BaseModel
from redis import Redis

from src.api.core.job_store import PREFIX


class JobQueue:
    """
    Fila FIFO dos jobs (anotação e fine-tuning)
    Responsabilidades: guardar o request de cada job, entregar o próximo ao worker,
    registrar o job em execução, pedidos de cancelamento e o heartbeat do worker
    """

    def __init__(self, redis: Redis):
        self._redis = redis
        self._queue = f"{PREFIX}:queue"              # LPUSH na entrada, BRPOPLPUSH na saída → FIFO
        self._current = f"{PREFIX}:queue:current"    # Job em execução (sobra aqui se o worker morrer)
        self._heartbeat = f"{PREFIX}:worker:heartbeat"  # Dono da fila (expira se o worker morrer)

    def _job_key(self, job_id: str) -> str:
        return f"{PREFIX}:job:{job_id}"

    def _cancel_key(self, job_id: str) -> str:
        return f"{PREFIX}:cancel:{job_id}"

    def push(self, kind: str, job_id: str, request: BaseModel, label: str) -> int:
        """Enfileira o job e devolve a posição dele na fila (1 = próximo)"""
        with self._redis.pipeline() as pipe:
            pipe.hset(self._job_key(job_id), mapping={"kind": kind, "label": label, "request": request.model_dump_json()})
            pipe.lpush(self._queue, job_id)
            _, position = pipe.execute()
        return position

    def pop(self, timeout: int) -> Optional[str]:
        """Bloqueia até timeout segundos pelo próximo job e o marca como em execução"""
        return self._redis.brpoplpush(self._queue, self._current, timeout)

    def finish(self, job_id: str) -> None:
        with self._redis.pipeline() as pipe:
            pipe.lrem(self._current, 0, job_id)
            pipe.delete(self._cancel_key(job_id))
            pipe.execute()

    def remove(self, job_id: str) -> bool:
        """Tira da fila um job que ainda não começou; False se ele já saiu dela"""
        return self._redis.lrem(self._queue, 0, job_id) > 0

    def forget(self, job_id: str) -> None:
        self._redis.delete(self._job_key(job_id), self._cancel_key(job_id))

    def job(self, job_id: str) -> Dict[str, str]:
        """kind, label e request (JSON) do job"""
        return self._redis.hgetall(self._job_key(job_id))

    def queued(self) -> List[str]:
        """Jobs aguardando, do próximo ao último"""
        return list(reversed(self._redis.lrange(self._queue, 0, -1)))

    def current(self) -> List[str]:
        return self._redis.lrange(self._current, 0, -1)

    def request_cancel(self, job_id: str) -> None:
        self._redis.set(self._cancel_key(job_id), 1)

    def cancel_requested(self, job_id: str) -> bool:
        return bool(self._redis.exists(self._cancel_key(job_id)))

    def claim_worker(self, token: str, ttl: int) -> bool:
        """Posse exclusiva da fila: só um worker consome por vez; False se outro já a tem"""
        return bool(self._redis.set(self._heartbeat, token, nx=True, ex=ttl))

    def renew_worker(self, token: str, ttl: int) -> bool:
        if self._redis.get(self._heartbeat) != token:
            return False
        return bool(self._redis.set(self._heartbeat, token, xx=True, ex=ttl))

    def release_worker(self, token: str) -> None:
        if self._redis.get(self._heartbeat) == token:
            self._redis.delete(self._heartbeat)

    def worker_alive(self) -> bool:
        return bool(self._redis.exists(self._heartbeat))
