"""Whom the judge ends once an answer has: what comes from the first process of its sandbox, and
nobody else. The processes here are made up, and no others can end."""

from __future__ import annotations

import contextlib
import itertools
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from deepgym import solution_runtime as runtime

_ON_LINUX = pytest.mark.skipif(sys.platform != 'linux', reason='needs /proc and descriptors')


class _Process:
    """One that is made up. It stands for its descriptor too."""

    def __init__(self, parent: int, since: str = 'then') -> None:
        self.parent, self.since, self.ended = parent, since, False


class _MadeUp(dict[int, _Process]):
    """Processes by their numbers. Number 1 is the first one of a sandbox, and 4 has been started by
    3. Once the runtime has asked for what *moment* names, 3 ends and its number goes to *stranger*,
    if there is one."""

    def __init__(self) -> None:
        super().__init__({1: _Process(0), 2: _Process(1), 3: _Process(1), 4: _Process(3)})
        self.moment = ''
        self.stranger: _Process | None = None

    def _passes(self, moment: str) -> None:
        if moment == self.moment:
            self.moment = ''
            self.end(self[3])
            del self[3]
            if self.stranger:
                self[3] = self.stranger

    def children(self, pid: int) -> list[int]:
        found = [number for number, each in self.items() if each.parent == pid]
        self._passes(f'the children of {pid}')
        return found

    @contextlib.contextmanager
    def pidfd(self, pid: int) -> Iterator[_Process | None]:
        found = self.get(pid)
        self._passes(f'a descriptor of {pid}')
        yield found

    def has_ended(self, process: _Process, wait: float = 0.0) -> bool:
        ended = process.ended
        if process is self.get(3):
            self._passes('the end of 3')
        return ended

    def stat(self, pid: str) -> list[str]:
        found = self[int(pid)]
        self._passes(f'the parent of {pid}')
        return ['S', str(found.parent), *[''] * 17, found.since]

    def end(self, process: _Process, _: int = 0) -> None:
        if process.ended:
            raise ProcessLookupError
        process.ended = True
        for each in self.values():
            if each.parent and self.get(each.parent) is process:
                each.parent = 1


_AT_ANY_MOMENT = pytest.mark.parametrize(
    'moment',
    [
        'the children of 1',
        'a descriptor of 3',
        'the end of 3',
        'the parent of 3',
        'the children of 3',
    ],
)


@pytest.fixture
def made_up(monkeypatch: pytest.MonkeyPatch) -> _MadeUp:
    """All that the runtime sees here, and can end."""
    there = _MadeUp()
    monkeypatch.setattr(runtime, '_all_children', there.children)
    monkeypatch.setattr(runtime, '_children', there.children)
    monkeypatch.setattr(runtime, '_pidfd', there.pidfd)
    monkeypatch.setattr(runtime, '_stat', there.stat)
    monkeypatch.setattr(runtime, '_has_ended', there.has_ended)
    monkeypatch.setattr(signal, 'pidfd_send_signal', there.end, raising=False)
    monkeypatch.setattr(os, 'kill', lambda pid, number: there.end(there[pid]))
    monkeypatch.setattr(os, 'getsid', there.__getitem__)
    return there


def test_one_look_takes_in_all_that_come_from_the_first_process(made_up: _MadeUp) -> None:
    told, ended = {1: 'then'}, set()
    assert runtime._end_all_from(1, told, ended)
    assert [number for number, each in made_up.items() if not each.ended] == [1]
    assert [*told] == [1, 3, 4, 2]  # the newest first, each with its own
    # That they have ended is known after the next look, and that nobody is left after one more.
    assert runtime._end_all_from(1, told, ended)
    assert not runtime._end_all_from(1, told, ended)


@pytest.mark.parametrize('parent', [99, 2])
@_AT_ANY_MOMENT
def test_a_stranger_that_gets_a_number_goes_on(made_up: _MadeUp, moment: str, parent: int) -> None:
    made_up.moment, made_up.stranger = moment, _Process(parent)
    made_up[2] = _Process(99, 'later')  # Another stranger has the number of one that was told.
    runtime._end_all_from(1, {1: 'then', 2: 'then'}, set())
    assert made_up[3] is made_up.stranger
    assert not made_up[3].ended and not made_up[2].ended


@_AT_ANY_MOMENT
def test_one_that_ends_by_itself_changes_nothing(made_up: _MadeUp, moment: str) -> None:
    made_up.moment = moment
    told, ended = {1: 'then'}, set()
    assert not all(runtime._end_all_from(1, told, ended) for _ in range(9))
    assert [number for number, each in made_up.items() if not each.ended] == [1]


def test_who_is_gone_has_no_children(monkeypatch: pytest.MonkeyPatch) -> None:
    assert runtime._all_children(2**31 - 1) == []
    monkeypatch.setattr(os, 'listdir', lambda path: ['1', '2'])
    monkeypatch.setattr(runtime, '_children', lambda process, thread: {'2': [5]}[thread])
    assert runtime._all_children(1) == [5]  # The thread 1 has ended since it was listed.


@pytest.mark.parametrize('since', ['earlier', 'then'], ids=['long ago', 'at a glance'])
def test_when_the_first_process_has_ended_nobody_looks(
    made_up: _MadeUp, monkeypatch: pytest.MonkeyPatch, since: str
) -> None:
    def has_ended(process: _Process, wait: float = 0.0) -> bool:
        return wait > 0 and since == 'then'  # Else the number 1 is a stranger's, who goes on.

    monkeypatch.setattr(runtime, '_has_ended', has_ended)
    monkeypatch.setattr(runtime, '_end_all_from', None)
    runtime._wait_for_the_rest((1, since))


def test_the_judge_looks_until_nobody_is_left(
    made_up: _MadeUp, monkeypatch: pytest.MonkeyPatch
) -> None:
    looks = [False, True, True]
    monkeypatch.setattr(runtime, '_end_all_from', lambda *_: looks.pop())
    runtime._wait_for_the_rest((1, 'then'))
    assert not looks


@pytest.mark.parametrize(
    ('since', 'fd'), [('then', None), ('', 7)], ids=['no descriptors', 'nobody tells when it began']
)
def test_in_doubt_it_waits_for_the_system(
    made_up: _MadeUp, monkeypatch: pytest.MonkeyPatch, since: str, fd: int | None
) -> None:
    looks = [[], [2], [2]]
    monkeypatch.setattr(runtime, '_pidfd', lambda pid: contextlib.nullcontext(fd))
    monkeypatch.setattr(runtime, '_has_ended', lambda fd, wait=0.0: False)
    monkeypatch.setattr(runtime, '_end_all_from', None)
    monkeypatch.setattr(runtime, '_children', lambda pid: looks.pop())
    runtime._wait_for_the_rest((1, since))
    assert not looks


@pytest.mark.parametrize('since', ['then', ''], ids=['it looks itself', 'the system does'])
def test_the_wait_has_an_end(made_up: _MadeUp, monkeypatch: pytest.MonkeyPatch, since: str) -> None:
    # Each look at the clock takes a second.
    clock = SimpleNamespace(monotonic=itertools.count().__next__, sleep=lambda wait: None)
    looks = iter(range(1, 10))
    monkeypatch.setattr(runtime, 'time', clock)
    monkeypatch.setattr(runtime, '_end_all_from', lambda *_: next(looks))
    monkeypatch.setattr(runtime, '_children', lambda pid: [next(looks)])
    runtime._wait_for_the_rest((1, since))
    assert next(looks, None) in (5, 6)


@_ON_LINUX
def test_what_another_thread_has_started_is_found_too() -> None:
    code = (
        'import subprocess, sys, threading\n'
        'def starts():\n'
        '    print(subprocess.Popen(["cat"]).pid, flush=True)\n'
        '    sys.stdin.read()\n'
        'threading.Thread(target=starts).start()\n'
    )
    pipes = {'stdin': subprocess.PIPE, 'stdout': subprocess.PIPE}
    with subprocess.Popen([sys.executable, '-c', code], **pipes) as process:
        started = int(process.stdout.readline())
        assert runtime._all_children(process.pid) == [started]
        process.stdin.close()


@_ON_LINUX
def test_the_end_of_a_process_is_waited_for() -> None:
    with subprocess.Popen(['sleep', '0.3']) as process, runtime._pidfd(process.pid) as fd:
        assert not runtime._has_ended(fd)
        assert not runtime._has_ended(fd, -1)  # To poll itself that is as long as it takes.
        assert runtime._has_ended(fd, 60)
