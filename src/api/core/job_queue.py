"""
Job Queue - Single Redis queue: the API enqueues the GPU jobs and the worker runs one at a time
"""

from typing import Dict, List, Optional

from pydantic import BaseModel
from redis import Redis

from src.api.core.job_store import PREFIX


class JobQueue:
    """
    FIFO queue of the jobs (annotation and fine-tuning)
    Responsibilities: store each job's request, hand the next one to the worker,
    record the running job, cancellation requests and the worker heartbeat
    """

    def __init__(self, redis: Redis):
        self._redis = redis
        self._queue = f"{PREFIX}:queue"              # LPUSH on entry, BRPOPLPUSH on exit → FIFO
        self._current = f"{PREFIX}:queue:current"    # Running job (left here if the worker dies)
        self._heartbeat = f"{PREFIX}:worker:heartbeat"  # Queue owner (expires if the worker dies)

    def _job_key(self, job_id: str) -> str:
        return f"{PREFIX}:job:{job_id}"

    def _cancel_key(self, job_id: str) -> str:
        return f"{PREFIX}:cancel:{job_id}"

    def push(self, kind: str, job_id: str, request: BaseModel, label: str) -> int:
        """Enqueues the job and returns its position in the queue (1 = next)"""
        with self._redis.pipeline() as pipe:
            pipe.hset(self._job_key(job_id), mapping={"kind": kind, "label": label, "request": request.model_dump_json()})
            pipe.lpush(self._queue, job_id)
            _, position = pipe.execute()
        return position

    def pop(self, timeout: int) -> Optional[str]:
        """Blocks up to timeout seconds for the next job and marks it as running"""
        return self._redis.brpoplpush(self._queue, self._current, timeout)

    def finish(self, job_id: str) -> None:
        with self._redis.pipeline() as pipe:
            pipe.lrem(self._current, 0, job_id)
            pipe.delete(self._cancel_key(job_id))
            pipe.execute()

    def remove(self, job_id: str) -> bool:
        """Removes from the queue a job that has not started yet; False if it already left it"""
        return self._redis.lrem(self._queue, 0, job_id) > 0

    def forget(self, job_id: str) -> None:
        self._redis.delete(self._job_key(job_id), self._cancel_key(job_id))

    def job(self, job_id: str) -> Dict[str, str]:
        """kind, label and request (JSON) of the job"""
        return self._redis.hgetall(self._job_key(job_id))

    def queued(self) -> List[str]:
        """Waiting jobs, from next to last"""
        return list(reversed(self._redis.lrange(self._queue, 0, -1)))

    def current(self) -> List[str]:
        return self._redis.lrange(self._current, 0, -1)

    def request_cancel(self, job_id: str) -> None:
        self._redis.set(self._cancel_key(job_id), 1)

    def cancel_requested(self, job_id: str) -> bool:
        return bool(self._redis.exists(self._cancel_key(job_id)))

    def claim_worker(self, token: str, ttl: int) -> bool:
        """Exclusive queue ownership: only one worker consumes at a time; False if another already has it"""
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
