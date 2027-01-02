"""The sandboxes that a command has open, and what becomes of them after Ctrl-C."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import sys
import threading

import pytest

from deepgym import cli_interrupt
from deepgym.exceptions import SandboxError
from deepgym.models import Environment
from deepgym.sandboxes import Sandbox, open_now, open_sandbox
from deepgym.sandboxes.docker import DockerContainer
from tests.test_sandboxes import FakeDaytona, provider_box

_WAIT = 30


class _Box:
    """One whose removal takes until *others* are being removed too, and then *works* or not."""

    def __init__(
        self, name: str, others: threading.Barrier, works: bool | Exception = True
    ) -> None:
        self.id = name
        self._others = others
        self._works = works
        self.tries = 0

    def delete(self) -> bool:
        self.tries += 1
        self._others.wait(_WAIT)
        if isinstance(self._works, Exception):
            raise self._works
        if self._works:
            open_now.discard(self)
        return self._works


def test_all_are_deleted_at_the_same_time_and_one_that_stays_is_named() -> None:
    both = threading.Barrier(2)
    gone, stays = _Box('gone', both), _Box('stays', both, works=False)
    open_now.add(gone)
    open_now.add(stays)

    open_now.delete_all()

    assert open_now.names() == ['stays'] and (gone.tries, stays.tries) == (1, 1)
    open_now.discard(stays)


def test_one_that_its_owner_dropped_is_nobodys_to_delete() -> None:
    open_now.add(_Box('dropped', threading.Barrier(1)))

    assert not open_now.names()


def test_one_that_is_starting_is_deleted_once_it_is_open() -> None:
    alone, waited_for = threading.Barrier(1), threading.Event()
    box, starts = _Box('late', alone), threading.Event()

    def start() -> None:
        with open_now.starting():
            starts.set()
            assert waited_for.wait(_WAIT)
            open_now.add(box)

    thread = threading.Thread(target=start)
    thread.start()
    assert starts.wait(_WAIT) and open_now.names() == ['one that was starting']
    threading.Timer(0.1, waited_for.set).start()

    open_now.delete_all()

    assert box.tries == 1 and not open_now.names()
    thread.join(_WAIT)


def test_one_that_was_starting_is_open_right_away(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Ctrl-C in between would miss it."""
    add, known = open_now.add, []

    def noted(box: _Box) -> None:
        known.append(open_now.names())
        add(box)

    monkeypatch.setattr(open_now, 'add', noted)
    box = open_now.opened(lambda: _Box('box', threading.Barrier(1)))

    assert known == [['one that was starting']] and open_now.names() == [box.id]


def test_a_start_that_takes_too_long_is_not_waited_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(open_now, '_STARTS_S', 0.05)
    with open_now.starting():
        open_now.delete_all()
        assert open_now.names() == ['one that was starting']
    assert not open_now.names()


def test_while_a_command_ends_none_starts_and_nothing_is_logged(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a run says as its sandbox goes is no news. Whoever calls main() goes on after it."""
    log, hears = logging.getLogger('deepgym'), signal.getsignal(signal.SIGINT)

    class Box(_Box):
        def delete(self) -> bool:
            log.warning('the sandbox is gone')
            with pytest.raises(SandboxError, match='interrupted'):
                open_sandbox('docker', 'image')
            return super().delete()

    box = Box('box', threading.Barrier(1))
    open_now.add(box)
    monkeypatch.setattr(cli_interrupt, 'kill_running', lambda: log.warning('its judge is killed'))
    with pytest.raises(SystemExit) as ended:
        cli_interrupt.end()

    assert ended.value.code == 130 and not caplog.text
    assert signal.getsignal(signal.SIGINT) == hears
    assert capsys.readouterr().err == '\nInterrupted. Deleting 1 sandbox.\n'
    with open_now.starting():
        log.warning('and on')
    assert 'and on' in caplog.text


def test_it_deletes_while_a_pager_does_not_read_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its pipe is full then, and the line that says so waits."""
    ours, its = os.pipe()
    os.set_blocking(its, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(its, bytes(4096))
    os.set_blocking(its, True)
    deleted, in_time = threading.Event(), []

    class Box(_Box):
        def delete(self) -> bool:
            deleted.set()
            return super().delete()

    def read_on() -> None:
        in_time.append(deleted.wait(_WAIT))
        while os.read(ours, 65536):
            pass

    box = Box('box', threading.Barrier(1))
    open_now.add(box)
    pager = threading.Thread(target=read_on)
    pager.start()
    with open(its, 'w') as pipe, pytest.raises(SystemExit):
        monkeypatch.setattr(sys, 'stderr', pipe)
        cli_interrupt.end()
    pager.join(_WAIT)
    os.close(ours)

    assert in_time == [True] and not open_now.names()


@pytest.mark.parametrize('works', [False, RuntimeError('no')])
def test_the_command_names_one_that_it_could_not_delete(
    capsys: pytest.CaptureFixture[str], works: bool | Exception
) -> None:
    box = _Box('box', threading.Barrier(1), works)
    open_now.add(box)

    with pytest.raises(SystemExit):
        cli_interrupt.end()

    assert capsys.readouterr().err == (
        '\nInterrupted. Deleting 1 sandbox.\nThese sandboxes may still run: box\n'
    )
    open_now.discard(box)


@pytest.fixture
def docker(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Docker's CLI: how it ends, and what it was asked."""
    says: dict[str, object] = {'run': 0, 'rm': 0, 'asked': []}

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        says['asked'].append(argv[1])
        assert len(says['asked']) < 50  # It ends in the same way however often it is run again.
        ends = says.get(argv[1], 0)
        if isinstance(ends, type):
            raise ends
        return subprocess.CompletedProcess(argv, ends, b'', b'No such image')

    monkeypatch.setattr(subprocess, 'run', run)
    return says


def test_a_container_is_open_until_it_is_removed(docker: dict[str, object]) -> None:
    box = open_sandbox('docker', 'image')
    assert open_now.names() == [box.id]

    assert box.delete() and not open_now.names()


@pytest.mark.parametrize('ends', [130, -2, 129, -15, KeyboardInterrupt])
def test_a_start_that_ctrl_c_ends_leaves_no_container(
    docker: dict[str, object], monkeypatch: pytest.MonkeyPatch, ends: int | type
) -> None:
    """In a thread the CLI alone hears it. Its container may run all the same, or come up when a
    first removal has found none."""
    docker['run'] = ends
    monkeypatch.setattr('time.sleep', docker['asked'].append)

    with pytest.raises(KeyboardInterrupt if ends is KeyboardInterrupt else SandboxError):
        DockerContainer('image')

    assert docker['asked'] == ['image', 'run', 'rm', 0.5, 'rm']


def test_a_start_that_fails_by_itself_has_none_to_remove(docker: dict[str, object]) -> None:
    docker['run'] = 125
    with pytest.raises(SandboxError, match='No such image'):
        DockerContainer('image')
    assert docker['asked'] == ['image', 'run']


def test_one_that_is_gone_already_is_not_open(docker: dict[str, object]) -> None:
    box = open_sandbox('docker', 'image')
    docker['rm'] = 1  # No such container, and the list says so too.
    assert box.delete() and not open_now.names()


def _opened(monkeypatch: pytest.MonkeyPatch, provider: str, deleted: object) -> Sandbox:
    """A sandbox of *provider* on a stand-in for its SDK, which calls *deleted* to delete it."""
    if provider == 'daytona':
        pytest.importorskip('daytona')
        from deepgym.sandboxes.daytona import DaytonaSandbox

        client = FakeDaytona([('id -u', 'root')])
        client.delete = deleted
        return DaytonaSandbox(client, Environment(task='t', verifier_code='return 1.0'))
    box, _, _ = provider_box(monkeypatch, provider)
    open_now.add(box)  # As open_sandbox does.
    setattr(box._sandbox, {'e2b': 'kill', 'modal': 'terminate'}[provider], deleted)
    return box


@pytest.mark.parametrize('provider', ['e2b', 'modal', 'daytona'])
def test_one_that_its_provider_does_not_delete_stays_open(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    refused = [RuntimeError('no')]

    def deleted(*args: object, **options: object) -> bool:
        if refused:
            raise refused[0]
        return True

    if provider == 'daytona':  # The others start in open_sandbox.
        with open_now.none_starts(), pytest.raises(SandboxError, match='interrupted'):
            _opened(monkeypatch, provider, deleted)
    box = _opened(monkeypatch, provider, deleted)
    assert not box.delete() and open_now.names() == [box.id]
    refused.clear()
    assert box.delete() and not open_now.names()
