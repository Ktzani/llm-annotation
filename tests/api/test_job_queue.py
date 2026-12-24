"""Redis job queue: status, FIFO order, cancellation and worker running one job at a time"""

import asyncio
from datetime import datetime

import fakeredis
import pytest
from fastapi import HTTPException
from pydantic import BaseModel

from src.api.core.job_queue import JobQueue
from src.api.core.job_store import JobStore
from src.api.core.job_worker import JobKind, JobWorker, WorkerLease
from src.api.schemas.fine_tuning.fine_tuning import FineTuningStatus
from src.api.services.queued_jobs import QueuedJobs


class FakeRequest(BaseModel):
    seconds: float = 0.0


@pytest.fixture
def redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def store(redis):
    return JobStore(redis, "fine-tuning", FineTuningStatus, "job_id")


@pytest.fixture
def queue(redis):
    return JobQueue(redis)


@pytest.fixture
def jobs(store, queue):
    return QueuedJobs("fine-tuning", store, queue)


def enqueue(jobs, job_id, seconds=0.0):
    return jobs.enqueue(job_id, FineTuningStatus(job_id=job_id, status="queued", created_at=datetime.now()),
                        FakeRequest(seconds=seconds), label=job_id)


def make_worker(store, queue, log):
    async def run(job_id, request):
        log.append(("start", job_id))
        store.update(job_id, status="running")
        try:
            await asyncio.sleep(request.seconds)
            store.update(job_id, status="completed")
        except asyncio.CancelledError:
            store.update(job_id, status="cancelled")
            raise
        finally:
            log.append(("end", job_id))

    worker = JobWorker(queue, {"fine-tuning": JobKind(store, FakeRequest, run)}, lease=WorkerLease(queue, ttl=1))
    worker.POLL_SECONDS = 0.05
    return worker


def test_store_roundtrip_and_partial_update(store):
    created = store.create(FineTuningStatus(job_id="a", status="queued", created_at=datetime.now()))
    store.update("a", status="running", started_at=datetime.now(), results={"f1": 0.9})
    store.update("a", progress=0.5)

    job = store.get("a")
    assert job.status == "running" and job.progress == 0.5 and job.results == {"f1": 0.9}
    assert job.created_at == created.created_at
    assert [j.job_id for j in store.list()] == ["a"]

    store.delete("a")
    assert store.get("a") is None and store.list() == []


def test_queue_is_fifo_and_reports_position(jobs, queue):
    for job_id in ("a", "b", "c"):
        enqueue(jobs, job_id)

    assert queue.queued() == ["a", "b", "c"]
    assert jobs.get("b").message.startswith("Na fila (posição 2 de 3)")
    assert [queue.pop(1) for _ in range(3)] == ["a", "b", "c"]


def test_cancel_queued_job_leaves_queue(jobs, queue, store):
    enqueue(jobs, "a")
    enqueue(jobs, "b")

    assert jobs.cancel("a") == "Job removido da fila"
    assert store.get("a").status == "cancelled"
    assert queue.queued() == ["b"]

    with pytest.raises(HTTPException) as err:
        jobs.cancel("a")
    assert err.value.status_code == 400


def test_delete_active_job_is_refused(jobs):
    enqueue(jobs, "a")
    with pytest.raises(HTTPException) as err:
        jobs.delete("a")
    assert err.value.status_code == 409


def test_worker_runs_one_job_at_a_time_in_order(jobs, queue, store):
    for job_id in ("a", "b", "c"):
        enqueue(jobs, job_id, seconds=0.05)
    log = []
    worker = make_worker(store, queue, log)

    async def scenario():
        task = asyncio.create_task(worker.run())
        while store.get("c").status != "completed":
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    assert log == [("start", "a"), ("end", "a"), ("start", "b"), ("end", "b"), ("start", "c"), ("end", "c")]
    assert queue.current() == [] and queue.queued() == []


def test_cancel_running_job_through_redis(jobs, queue, store):
    enqueue(jobs, "a", seconds=30)
    enqueue(jobs, "b")
    worker = make_worker(store, queue, [])

    async def scenario():
        task = asyncio.create_task(worker.run())
        while store.get("a").status != "running":
            await asyncio.sleep(0.02)
        assert jobs.cancel("a") == "Cancelamento solicitado"
        while store.get("b").status != "completed":
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    assert store.get("a").status == "cancelled"


def test_stopping_worker_cancels_running_job_and_keeps_queue(jobs, queue, store):
    enqueue(jobs, "a", seconds=30)
    enqueue(jobs, "b")
    worker = make_worker(store, queue, [])

    async def scenario():
        task = asyncio.create_task(worker.run())
        while store.get("a").status != "running":
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    assert store.get("a").status == "cancelled"
    assert queue.queued() == ["b"] and queue.current() == []


def test_recover_marks_job_killed_mid_run_as_failed(jobs, queue, store):
    enqueue(jobs, "a")
    queue.pop(1)                      # Worker picked up the job...
    store.update("a", status="running")  # ...and died with kill -9

    make_worker(store, queue, [])._recover()

    assert store.get("a").status == "failed"
    assert queue.current() == []


def test_second_worker_waits_while_another_owns_the_queue(jobs, queue, store):
    enqueue(jobs, "a")
    assert queue.claim_worker("outro-worker", 30)
    log = []
    worker = make_worker(store, queue, log)

    async def scenario():
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0.5)
        assert log == [] and queue.queued() == ["a"]  # Nothing runs while the other worker owns the queue
        queue.release_worker("outro-worker")
        while store.get("a").status != "completed":
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    assert log == [("start", "a"), ("end", "a")]
    assert not queue.worker_alive()  # Ownership released on shutdown


def test_lease_is_exclusive(queue):
    assert queue.claim_worker("w1", 30)
    assert not queue.claim_worker("w2", 30)
    assert not queue.renew_worker("w2", 30)
    queue.release_worker("w2")                  # A non-owner does not release it
    assert queue.worker_alive()
    queue.release_worker("w1")
    assert queue.claim_worker("w2", 30)
