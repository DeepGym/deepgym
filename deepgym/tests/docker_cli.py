"""A stand-in docker CLI for DockerContainer tests: no daemon, no container."""

import subprocess
import types
from collections.abc import Callable

import pytest

from deepgym.sandboxes.docker import DockerContainer

ExecAnswer = Callable[[list[str], bytes | None], subprocess.CompletedProcess]
"""Answers one ``docker exec``, given its argv and the bytes sent to its stdin."""


def exec_answering(
    monkeypatch: pytest.MonkeyPatch, exec_answer: ExecAnswer, listing: Exception | None = None
) -> DockerContainer:
    """Fake the docker CLI: exec runs *exec_answer*; the listing shows the container running,
    or raises *listing* (a daemon that can't answer)."""

    def fake_run(
        argv: list[str], *, input: bytes | None = None, **kwargs: object
    ) -> subprocess.CompletedProcess:
        if argv[1] == 'exec':
            return exec_answer(argv, input)
        return subprocess.CompletedProcess(argv, 0, b'', b'')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    box = DockerContainer(image='img')

    def running() -> list[types.SimpleNamespace]:
        if listing is not None:
            raise listing
        return [types.SimpleNamespace(id=box.id)]

    monkeypatch.setattr(box, 'running', running)
    return box
