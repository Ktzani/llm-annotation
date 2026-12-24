"""
Job Store - Job status in Redis (survives API and worker restarts)
"""

import json
from typing import Generic, List, Optional, Type, TypeVar

from pydantic import BaseModel
from redis import Redis

PREFIX = "llm-annotation"

Status = TypeVar("Status", bound=BaseModel)


class JobStore(Generic[Status]):
    """
    Stores the status of one job type: one hash per job (one field per attribute) and an index by creation
    Field by field, the API (cancellation) and the worker (progress) update the same job without overwriting each other
    """

    def __init__(self, redis: Redis, kind: str, model: Type[Status], id_field: str):
        self._redis = redis
        self._model = model
        self._id_field = id_field
        self._prefix = f"{PREFIX}:{kind}"
        self._index = f"{self._prefix}:index"

    def _key(self, job_id: str) -> str:
        return f"{self._prefix}:{job_id}"

    def create(self, status: Status) -> Status:
        job_id = getattr(status, self._id_field)
        fields = {k: json.dumps(v) for k, v in status.model_dump(mode="json").items()}
        with self._redis.pipeline() as pipe:
            pipe.hset(self._key(job_id), mapping=fields)
            pipe.zadd(self._index, {job_id: status.created_at.timestamp()})
            pipe.execute()
        return status

    def get(self, job_id: str) -> Optional[Status]:
        raw = self._redis.hgetall(self._key(job_id))
        return self._model.model_validate({k: json.loads(v) for k, v in raw.items()}) if raw else None

    def list(self) -> List[Status]:
        """Jobs in creation order"""
        return [job for job_id in self._redis.zrange(self._index, 0, -1) if (job := self.get(job_id))]

    def update(self, job_id: str, **fields) -> None:
        """Writes only the given fields (validated by the model)"""
        current = self.get(job_id)
        if current is None:
            raise KeyError(f"Job {job_id} não encontrado")
        updated = self._model.model_validate({**current.model_dump(), **fields})
        values = updated.model_dump(mode="json", include=set(fields))
        self._redis.hset(self._key(job_id), mapping={k: json.dumps(v) for k, v in values.items()})

    def delete(self, job_id: str) -> None:
        with self._redis.pipeline() as pipe:
            pipe.delete(self._key(job_id))
            pipe.zrem(self._index, job_id)
            pipe.execute()
