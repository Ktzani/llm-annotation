"""Binary annotation in the queue: the route enqueues, the worker runs the runner and cancellation goes through the /annotation routes"""

import asyncio
import json
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient

from src.api.core import state
from src.api.core.job_worker import JobWorker
from src.api.server import app
from src.api.services import binary_annotation_runner
from src.api.worker import KINDS

EXPERIMENT = json.loads(Path("src/api/experiments/binary_annotation/exemplo_tickets.json").read_text(encoding="utf-8"))


class FakePipeline:
    """Replaces BinaryAnnotationPipeline: does not call the models"""
    seconds = 0.0

    def __init__(self, config):
        pass

    async def run(self, run_type):
        await asyncio.sleep(self.seconds)
        return Path("saida"), ["texto 1", "texto 2"], ["0", "1"], None


@pytest.fixture
def client(monkeypatch):
    redis = fakeredis.FakeRedis(decode_responses=True)
    for redis_user in (state.annotation_jobs, state.fine_tuning_jobs, state.job_queue):
        monkeypatch.setattr(redis_user, "_redis", redis)
    monkeypatch.setattr(binary_annotation_runner, "BinaryAnnotationPipeline", FakePipeline)
    monkeypatch.setattr(JobWorker, "POLL_SECONDS", 0.05)
    return TestClient(app)


def enqueue(client) -> str:
    created = client.post("/binary-annotation/", json=EXPERIMENT).json()
    assert created["status"] == "queued"
    return created["annotation_id"]


def next_job():
    """The worker takes the next job from the queue and runs it (the request comes back from the JSON saved in Redis)"""
    return JobWorker(state.job_queue, KINDS).execute(state.job_queue.pop(1))


def test_binary_annotation_enters_the_shared_queue(client):
    first = client.post("/annotation/", json={"dataset_name": "exemplo_tickets"}).json()["annotation_id"]
    binary = enqueue(client)

    assert state.job_queue.queued() == [first, binary]
    assert state.job_queue.job(binary)["kind"] == "binary-annotation"
    assert client.get(f"/annotation/{binary}").json()["message"].startswith("Na fila (posição 2 de 2)")


def test_worker_runs_binary_annotation(client):
    job_id = enqueue(client)
    asyncio.run(next_job())

    job = client.get(f"/annotation/{job_id}").json()
    assert job["status"] == "completed"
    assert job["results"]["num_texts"] == 2 and job["results"]["num_models"] == len(EXPERIMENT["models"])
    assert state.job_queue.current() == []


def test_cancel_running_binary_annotation_through_annotation_route(client, monkeypatch):
    monkeypatch.setattr(FakePipeline, "seconds", 30)
    job_id = enqueue(client)

    async def scenario():
        task = asyncio.create_task(next_job())
        while client.get(f"/annotation/{job_id}").json()["status"] != "running":
            await asyncio.sleep(0.02)
        assert client.post(f"/annotation/{job_id}/cancel").json()["message"] == "Cancelamento solicitado"
        await task

    asyncio.run(asyncio.wait_for(scenario(), timeout=10))
    job = client.get(f"/annotation/{job_id}").json()
    assert job["status"] == "cancelled" and job["results"]["checkpoint"].endswith("intermediate.csv")
