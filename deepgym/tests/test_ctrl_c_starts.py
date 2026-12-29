"""Ctrl-C while a sandbox starts: its provider has it already, and only a start that goes on to its
end says which one it is."""

from __future__ import annotations

import signal
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.builder_start import check_ready
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, Environment, MultiTurnEnvironment
from deepgym.qa.outage import QAClient
from deepgym.sandboxes import ExecResult, open_now
from deepgym.sandboxes.docker import DockerContainer
from tests.test_sandboxes import FakeDaytona

_SINGLE = Environment(task='t', verifier_code='return 1.0')
_EPISODE = MultiTurnEnvironment(task='t', verifier_code='return 1.0')


def _qa() -> QAClient:
    return QAClient(DeepGym(mode='daytona'))


@pytest.fixture
def daytona(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    heeds_ctrl_c: None,
) -> list[types.SimpleNamespace]:
    """The sandboxes of a stand-in for Daytona. While it answers for the last of as many as the
    test asks for, Ctrl-C is pressed."""
    pytest.importorskip('daytona')
    client = FakeDaytona([('id -u', 'root')])
    create = client.create

    def answer_late(*args: object, **options: object) -> types.SimpleNamespace:
        box = create(*args, **options)
        if len(client.boxes) == getattr(request, 'param', 1):
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(0.2)
        return box

    monkeypatch.setattr(client, 'create', answer_late)
    monkeypatch.setattr(DeepGym, '_init_daytona', staticmethod(lambda *_, **__: client))
    return client.boxes


def test_the_command_deletes_the_sandbox_that_it_was_starting(
    daytona: list[types.SimpleNamespace],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    monkeypatch.setattr(
        sys, 'argv', ['deepgym', 'run', str(gym), '--solution', 'x = 1', '--mode', 'daytona']
    )
    with pytest.raises(SystemExit) as ended:
        main()

    assert ended.value.code == 130 and 'Deleting 1 sandbox.' in capsys.readouterr().err
    (box,) = daytona
    assert box.events[-1] == 'deleted'


@pytest.mark.parametrize(
    ('daytona', 'ask'),
    [
        (1, lambda: _qa().run(_SINGLE, 'x = 1')),
        (1, lambda: _qa().run_episode(_EPISODE, lambda _: Action.done())),
        (1, lambda: _qa().is_down(_SINGLE)),
        (1, lambda: check_ready('codex', 'daytona')),
        (2, lambda: check_ready('codex', 'daytona', 'image')),
    ],
    indirect=['daytona'],
    ids=['a run', 'an episode', 'a trial', 'the trial of a build', 'the trial of an image'],
)
def test_so_does_what_waits_for_one_run_in_its_own_thread(
    daytona: list[types.SimpleNamespace], ask: Callable[[], object]
) -> None:
    with pytest.raises(KeyboardInterrupt):
        ask()
    open_now.delete_all()

    assert [box.events[-1] for box in daytona] == ['deleted'] * len(daytona)


def test_the_sandbox_that_tries_a_provider_is_open_like_any_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_in_it = []

    def exec_(box: DockerContainer, *_: object, **__: object) -> ExecResult:
        open_in_it.append(open_now.names() == [box.id])
        return ExecResult(0, '')

    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    monkeypatch.setattr(DockerContainer, '__init__', lambda box: setattr(box, 'id', 'box'))
    monkeypatch.setattr(DockerContainer, 'exec', exec_)
    monkeypatch.setattr(DockerContainer, 'delete', open_now.discard)

    DeepGym(mode='docker').try_provider(_SINGLE)

    assert open_in_it == [True] and not open_now.names()
