"""One Ctrl-C ends a server with the runs that it has going, and so does another stop."""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tests.test_ctrl_c import _DEEPGYM, _HANGS, _LONG_S, _after_ctrl_c, _running, _runs, _until
from tests.test_stops_of_everything import _ANSWER, _env, _judge

_WAITS = """import os, time
from deepgym.console.runner import Runner
Runner._execute = lambda *_: time.sleep(600)
os.environ['DEEPGYM_CONSOLE_TOKEN'] = 'x' * 32
"""


def _answer(process: subprocess.Popen[str], path: str, body: object) -> int:
    """The status with which the server that *process* starts answers *body*, posted to *path*."""
    return _whole_answer(process, path, body)[0]


def _whole_answer(process: subprocess.Popen[str], path: str, body: object) -> tuple[int, Any]:
    """The same, and what it says."""
    port = next(
        found[1]
        for line in process.stderr
        if (found := re.search(r'running on http://127\.0\.0\.1:(\d+)', line))
    )
    client = http.client.HTTPConnection('127.0.0.1', int(port))
    headers = {'Content-Type': 'application/json', 'X-DeepGym-Token': 'x' * 32}
    client.request('POST', path, json.dumps(body), headers)
    try:
        response = client.getresponse()
        return response.status, json.load(response)
    finally:
        client.close()


@pytest.mark.parametrize(
    ('stop', 'code'), [(signal.SIGINT, 130), (signal.SIGTERM, -15), (signal.SIGHUP, -1)]
)
def test_one_ctrl_c_ends_a_server_with_its_jobs(
    stop: signal.Signals, code: int, tmp_path: Path
) -> None:
    """The server itself ends at once, but Python would wait for the threads of its jobs. systemd
    takes the signal for a good end of a server that it stops, and an exit code for a failure."""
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


_TELLS = """
from deepgym import process_groups
print(process_groups.watcher().pid, flush=True)
"""


def _stopped_at_work(folder: Path, path: str, **asked: object) -> tuple[int, Any]:
    """What a server answers that is stopped while a judge is at work for it, asked at *path*. It
    finishes that request before it ends."""
    body = {'environment': _env(folder).model_dump(mode='json'), **asked}
    args = ['--host', '127.0.0.1', '--port', '0', '--no-auth', '--allow-local-exec']
    with (
        ThreadPoolExecutor(1) as pool,
        _running(folder, _TELLS + _DEEPGYM, 'serve', *args) as server,
    ):
        watcher = int(server.stdout.readline())
        answer = pool.submit(_whole_answer, server, path, body)
        for hit in (_judge(folder), watcher, server.pid):
            os.kill(hit, signal.SIGTERM)
        said = answer.result(_LONG_S)
        server.communicate(timeout=_LONG_S)
    assert server.returncode == -signal.SIGTERM
    return said


def test_a_server_answers_the_request_at_work_with_no_score(tmp_path: Path) -> None:
    status, said = _stopped_at_work(tmp_path, '/v1/run', model_output=_ANSWER)

    assert (status, 'interrupted' in said['detail']) == (502, True)


def test_a_score_from_before_the_stop_still_goes_out(tmp_path: Path) -> None:
    outputs = ['def f(n): return 0', _ANSWER]
    status, said = _stopped_at_work(tmp_path, '/v1/run/batch', outputs=outputs, max_parallel=1)

    assert status == 200
    assert [(each['score'], each['has_verdict']) for each in said['results']] == [
        (0.0, True),
        (0.0, False),
    ]
