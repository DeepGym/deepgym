"""Shared setup for the console tests: an app on temp paths and a client that sends its token."""

from pathlib import Path

from fastapi.testclient import TestClient

from deepgym.console.app import create_app
from deepgym.console.security import TOKEN_HEADER

TOKEN = 'test-token'


def make_client(tmp_path: Path, **kwargs: object) -> TestClient:
    """Console on a temp database, QA dir and traces directory; requests carry the launch token."""
    kwargs.setdefault('trace_dir', tmp_path / 'traces')  # never the real traces directory
    kwargs.setdefault('builds_dir', tmp_path / 'builds')  # nor the real build records
    kwargs.setdefault('datasets_dir', tmp_path / 'datasets')
    app = create_app(tmp_path / 'console.db', tmp_path / 'qa', token=TOKEN, **kwargs)
    return TestClient(app, headers={TOKEN_HEADER: TOKEN})
