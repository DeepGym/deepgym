"""How long E2B may take for each request to a sandbox. It holds the exit code of a command that
ended for 30 s only, so a question that hangs has to leave time for the next one."""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.sandboxes.protocol import ExecResult
from tests.e2b_clock import time
from tests.e2b_exec_support import (
    BAD_GATEWAY,
    CONTACT,
    OUTPUT,
    PROCESSES,
    Client,
    UnreachableError,
    open_e2b,
)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_e2b(monkeypatch, tmp_path)


def test_one_that_hangs_is_asked_again_in_time(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    box, client = e2b
    for module, limit in (
        (PROCESSES, 'QUESTION_S'),
        (PROCESSES, '_CONNECT_S'),
        (OUTPUT, 'QUESTION_S'),
    ):
        monkeypatch.setattr(sys.modules[module], limit, 0.2)
    hangs = math.inf
    # The search for it twice, its exit code, and whether its record is whole.
    client.plan = ['drop:0.1']
    client.answers = [hangs, hangs, None, hangs, None, None, hangs]
    started = time.monotonic()
    assert box.exec('sleep 0.3; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')
    assert not client.answers and time.monotonic() - started < 4


def test_each_request_names_its_limit(e2b: tuple[object, Client]) -> None:
    """The SDK would take the one of the request for the sandbox, which is the longest."""
    box, client = e2b
    limits: dict[str, float] = {}

    def noted(what: str, call: Callable[..., object]) -> Callable[..., object]:
        def asked(*args: object, **options: object) -> object:
            named = 'mark' if args and str(args[0]).endswith('.done') else what
            limits.setdefault(named, options['request_timeout'])
            return call(*args, **options)

        return asked

    client.commands.list = noted('list', client.commands.list)
    client.files.read = noted('record', client.files.read)
    client.get_info = noted('state', client.get_info)
    client.files.write = noted('file', lambda *args, **options: None)
    client.files.write_files = noted('files', lambda *args, **options: None)
    saved = types.SimpleNamespace(snapshot_id='saved')
    client.create_snapshot = noted('snapshot', lambda **options: saved)
    client.kill = noted('delete', lambda **options: None)
    sys.modules['e2b'].Sandbox.delete_snapshot = client.deleted.append

    client.plan, client.answers = ['drop:0.1'], [UnreachableError(BAD_GATEWAY)]
    assert box.exec('sleep 0.3; echo out', timeout=30) == ExecResult(0, 'out\n')
    box.upload(b'x', '/tmp/x')
    box.upload_together([(b'x', '/tmp/x'), (b'y', '/tmp/y')])
    with box.snapshot():
        pass
    box.delete()

    assert limits == {
        'list': 15, 'state': 15, 'mark': 15, 'record': 60, 'file': 60, 'files': 60,
        'snapshot': 60, 'delete': 60,
    }  # fmt: skip
    assert sys.modules[CONTACT].QUESTION_S == 15
