"""The records E2B commands keep of what they print, on the stand-in SDK of e2b_exec_support.py:
each stays while its command runs, whatever runs beside it, and the next command deletes it
once it ended, however it ended (see test_e2b_exec_recovery.py for what they give back)."""

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxError
from deepgym.sandboxes.protocol import ExecResult, SandboxTimeoutError
from tests.e2b_exec_support import Client, open_e2b


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_e2b(monkeypatch, tmp_path)


@pytest.mark.parametrize('ending', ['result', 'timeout', 'no-verdict'])
def test_each_command_deletes_the_records_of_the_one_before(
    e2b: tuple[object, Client], tmp_path: Path, ending: str
) -> None:
    """However that one ended, and once: the list of records to delete does not grow."""
    box, client = e2b
    if ending == 'result':
        box.exec('echo one')
    elif ending == 'timeout':
        with pytest.raises(SandboxTimeoutError):
            box.exec('sleep 5', timeout=0.2)
    else:
        client.plan, client.forgets = ['drop:0'], True
        with pytest.raises(SandboxError, match='no longer holds its exit code'):
            box.exec('sleep 0.2')
    first = {path.name for path in (tmp_path / 'records').iterdir()}
    box.exec('echo two')
    second = {path.name for path in (tmp_path / 'records').iterdir()}
    assert len(first) == len(second) == 4 and not first & second
    box.exec('echo three')
    *_, third = client.processes.values()
    assert not any(name.partition('.')[0] in third.args[-1] for name in first)


def test_a_command_run_beside_another_leaves_that_ones_record(
    e2b: tuple[object, Client], tmp_path: Path
) -> None:
    """The host relay reads a request out of the sandbox while its polls go on: a read whose
    stream is lost still gives its whole output after a poll came and went."""
    box, client = e2b
    kept, polled = tmp_path / 'kept', tmp_path / 'polled'
    read = (
        f'echo out; until grep -qs out {tmp_path}/records/*.out; do sleep 0.01; done; '
        f'touch {kept}; until [ -e {polled} ]; do sleep 0.01; done'
    )
    client.plan = ['drop:0']
    with ThreadPoolExecutor(1) as beside:
        result = beside.submit(box.exec, read, timeout=30)
        while not (kept.exists() or result.done()):  # until its record holds its output
            time.sleep(0.01)
        box.exec('echo poll')
        polled.touch()
        assert result.result() == ExecResult(0, 'out\n')


_PAGE = '<!DOCTYPE html><html><body>One moment, please</body></html>'


def _gives(client: Client, part: str, instead: Callable[[bytes], str | bytes], times: int) -> None:
    """The next *times* that the *part* of a record is read, E2B gives *instead* of what it is."""
    read, left = client.files.read, [None] * times

    def given(path: str, format: str = 'text', **options: object) -> str | bytes:
        whole = read(path, format, **options)
        if not path.endswith(part) or not left:
            return whole
        left.pop()
        return instead(whole)

    client.files.read = given


@pytest.mark.parametrize(
    ('part', 'instead'),
    [
        ('.out.done', lambda _: _PAGE),
        ('.err.done', lambda _: _PAGE),
        ('.out', lambda _: _PAGE.encode()),
        ('.err', lambda _: _PAGE.encode()),
        ('.out', lambda whole: whole[:-1]),
        ('.err', lambda _: b''),
    ],
    ids=['a page as its mark', 'the other', 'a page', 'the other copy', 'a part', 'nothing'],
)
def test_what_is_not_the_record_is_asked_for_again(
    e2b: tuple[object, Client], part: str, instead: Callable[[bytes], str | bytes]
) -> None:
    """E2B's front end can answer 200 with a page, and a download can be cut. Neither is what the
    command printed."""
    box, client = e2b
    _gives(client, part, instead, times=3)
    client.plan = ['drop:0.1']
    printed = box.exec('sleep 0.2; echo out; echo err >&2; exit 3', timeout=30)
    assert printed == ExecResult(3, 'out\nerr\n')


@pytest.mark.parametrize(
    'mark', ['', '1 4\n', '0\n'], ids=['a full disk', 'its tee failed', 'no size']
)
def test_a_copy_that_was_not_written_whole_stays_incomplete(
    e2b: tuple[object, Client], mark: str
) -> None:
    """It is not asked for again."""
    box, client = e2b
    _gives(client, '.out.done', lambda _: mark, times=1)
    client.plan = ['drop:0.1']
    with pytest.raises(SandboxError, match='its record is incomplete'):
        box.exec('sleep 0.2; echo out', timeout=30)


def test_reading_the_record_back_does_not_count_against_the_commands_deadline(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command exits 137 by itself at once, a code a timeout has too, and E2B says so well
    before its deadline (1 s). Only reading its record back takes longer than that."""
    box, client = e2b
    read = client.read

    def slowly(*args: object, **options: object) -> str | bytes:
        time.sleep(0.3)
        return read(*args, **options)

    monkeypatch.setattr(client.files, 'read', slowly)
    client.plan = ['drop:0.1']
    assert box.exec('echo out; exit 137', timeout=1) == ExecResult(137, 'out\n')
