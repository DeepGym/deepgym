"""One Ctrl-C ends a server with the runs that it has going."""

from __future__ import annotations

import http.client
import json
import re
from pathlib import Path

from tests.test_ctrl_c import _DEEPGYM, _HANGS, _after_ctrl_c, _running, _runs, _until


def test_one_ctrl_c_ends_a_server_with_its_jobs(tmp_path: Path) -> None:
    """The server itself ends at once, but Python would wait for the threads of its jobs."""
    (started := tmp_path / 'started').mkdir()
    env = {'task': 't', 'verifier_code': _HANGS.format(started=str(started)), 'timeout': 600}
    job = {'environment': env, 'outputs': ['x = 1'] * 5, 'max_parallel': 2}
    args = ['--host', '127.0.0.1', '--port', '0', '--no-auth', '--allow-local-exec']
    with _running(tmp_path, _DEEPGYM, 'serve', *args) as process:
        port = next(
            found[1]
            for line in process.stderr
            if (found := re.search(r'running on http://127\.0\.0\.1:(\d+)', line))
        )
        client = http.client.HTTPConnection('127.0.0.1', int(port))
        client.request(
            'POST', '/v1/jobs/batch', json.dumps(job), {'Content-Type': 'application/json'}
        )
        assert client.getresponse().status == 202
        client.close()
        _until(lambda: len([*started.iterdir()]) == 2)
        said = _after_ctrl_c(process)

    judges = [int(path.name) for path in started.iterdir()]
    assert process.returncode == 130 and 'Traceback' not in said
    assert said.endswith('\nInterrupted.\n')
    _until(lambda: not any(map(_runs, judges)))
    assert len(judges) == 2  # None of the three that were queued.
