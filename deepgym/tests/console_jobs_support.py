"""Helpers the console job tests share: start a job, wait for it, serve an environment."""

import time

import pytest
from fastapi.testclient import TestClient

from deepgym.models import MultiTurnEnvironment


def wait_job(
    client: TestClient, job_id: str, until: str = 'completed', timeout_s: float = 60
) -> dict:
    """Poll job *job_id* until its status is *until*; return it."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = client.get(f'/api/jobs/{job_id}').json()
        if job['status'] == until:
            return job
        time.sleep(0.05)
    raise AssertionError(f'job {job_id} did not reach {until} in {timeout_s}s')


def start_job(client: TestClient, **body: object) -> dict:
    """Start a job of *body*, which must be accepted; return it."""
    response = client.post('/api/jobs', json=body)
    assert response.status_code == 202, response.text
    return response.json()


def serve_env(monkeypatch: pytest.MonkeyPatch, env: MultiTurnEnvironment) -> None:
    """Serve *env* under any name the job asks for."""
    monkeypatch.setattr('deepgym.console.jobs.load_or_404', lambda name: env)
