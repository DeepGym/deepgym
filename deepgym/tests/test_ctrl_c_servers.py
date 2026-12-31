"""One Ctrl-C ends a server with the runs that it has going, and so does another stop."""

from __future__ import annotations

import http.client
import json
import re
import signal
import subprocess
from pathlib import Path

import pytest

from tests.test_ctrl_c import _DEEPGYM, _HANGS, _after_ctrl_c, _running, _runs, _until

_WAITS = """import os, time
from deepgym.console.runner import Runner
Runner._execute = lambda *_: time.sleep(600)
os.environ['DEEPGYM_CONSOLE_TOKEN'] = 'x' * 32
"""


def _answer(process: subprocess.Popen[str], path: str, body: object) -> int:
    """The status with which the server that *process* starts answers *body*, posted to *path*."""
    port = next(
        found[1]
        for line in process.stderr
        if (found := re.search(r'running on http://127\.0\.0\.1:(\d+)', line))
    )
    client = http.client.HTTPConnection('127.0.0.1', int(port))
    headers = {'Content-Type': 'application/json', 'X-DeepGym-Token': 'x' * 32}
    client.request('POST', path, json.dumps(body), headers)
    try:
        return client.getresponse().status
    finally:
        client.close()


@pytest.mark.parametrize(
    ('stop', 'code'), [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)]
)
def test_one_ctrl_c_ends_a_server_with_its_jobs(
    stop: signal.Signals, code: int, tmp_path: Path
) -> None:
    """The server itself ends at once, but Python would wait for the threads of its jobs."""
    (started := tmp_path / 'started').mkdir()
    env = {'task': 't', 'verifier_code': _HANGS.format(started=str(started)), 'timeout': 600}
    job = {'environment': env, 'outputs': ['x = 1'] * 5, 'max_parallel': 2}
    args = ['--host', '127.0.0.1', '--port', '0', '--no-auth', '--allow-local-exec']
    with _running(tmp_path, _DEEPGYM, 'serve', *args) as process:
        assert _answer(process, '/v1/jobs/batch', job) == 202
        _until(lambda: len([*started.iterdir()]) == 2)
        said = _after_ctrl_c(process, stop=stop)

    judges = [int(path.name) for path in started.iterdir()]
    assert process.returncode == code and 'Traceback' not in said
    assert said.endswith('\nInterrupted.\n')
    _until(lambda: not any(map(_runs, judges)))
    assert len(judges) == 2  # None of the three that were queued.


def test_one_ctrl_c_ends_the_ui_though_a_run_goes_on(tmp_path: Path) -> None:
    """As one does that waits for a model's answer: no process of ours is there to be ended. A
    thread that serves a request has started its thread, and both are daemons."""
    with _running(tmp_path, _WAITS + _DEEPGYM, 'console', '--port', '0') as process:
        assert _answer(process, '/api/runs', {'environments': ['two_sum']}) == 202
        said = _after_ctrl_c(process)

    assert process.returncode == 130 and 'Traceback' not in said
    assert said.endswith('\nInterrupted.\n')
