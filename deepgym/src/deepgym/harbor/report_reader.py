"""Print what a Harbor task's tests report of each test, for the grader.

The report is in the Common Test Report Format (https://ctrf.io), as ``pytest --ctrf`` writes it. A
grader runs this standalone in the sandbox (``python3 -I -S -c SOURCE REPORT``), stdlib only, once
the tests have ended. The answer's code ran beside them and may have left anything there, so only a
plain file of a bounded size is read, in bounded memory.

It prints one line of JSON: ``{"tests": [[name, status, reason], ...]}``, ``{"problem": why}`` for a
file that can't be read, or nothing if there is none. More of a failed test than the reason is not
needed, as the tests print their own output.
"""

from __future__ import annotations

import contextlib
import json
import os
import resource
import stat
import sys
from typing import Any

MAX_BYTES = 64 << 20
MAX_TESTS = 100_000
_MEMORY = 1 << 30
_NOT_RUN = ('skipped', 'pending')


def told(path: str) -> dict[str, Any] | None:
    """What the report at *path* says, or why it can't be read. None if there is none."""
    try:
        handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return {'problem': 'it is a link' if os.path.islink(path) else str(exc.strerror)}
    if not stat.S_ISREG(os.fstat(handle).st_mode):
        os.close(handle)
        return {'problem': 'it is no file'}
    with open(handle, 'rb') as file:
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return {'problem': f'it has more than {MAX_BYTES >> 20} MB'}
    try:
        tests = json.loads(data)['results']['tests']
        if len(tests) > MAX_TESTS:
            return {'problem': f'it lists {len(tests)} tests, more than {MAX_TESTS}'}
        ran = [test for test in tests if test['status'] not in _NOT_RUN]
        return {'tests': [[_name(test), _text(test['status']), _why(test)] for test in ran]}
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, MemoryError) as exc:
        return {'problem': f'it is not in the Common Test Report Format ({type(exc).__name__})'}


def _text(value: Any) -> str:
    """*value*, which has to be text, with what no file can hold written out (half an emoji)."""
    if not isinstance(value, str):
        raise TypeError(f'{type(value).__name__} in place of text')
    return value.encode(errors='backslashreplace').decode()


def _name(test: dict[str, Any]) -> str:
    """The test's name behind those of its suites. pytest's name has them already, between colons:
    ``tests/test_cart.py::TestCart::test_total``."""
    name, suites = _text(test['name']), test.get('suite') or []
    suites = [suites] if isinstance(suites, str) else suites
    return ' > '.join([*(_text(suite) for suite in suites if suite not in name.split('::')), name])


def _why(test: dict[str, Any]) -> str:
    """Why *test* did not pass. pytest marks the reason in its trace with E, and its message only
    says that there was an error."""
    if test['status'] == 'passed':
        return ''
    trace = test.get('trace') or ''
    marked = [line[1:].strip() for line in trace.splitlines() if line.startswith('E ')]
    return _text('\n'.join(marked) or test.get('message') or trace)


if __name__ == '__main__':
    with contextlib.suppress(OSError, ValueError):  # not every system has this limit
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY, _MEMORY))
    said = told(sys.argv[1])
    if said is not None:
        print(json.dumps(said))
