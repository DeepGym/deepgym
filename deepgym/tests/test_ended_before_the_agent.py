"""A container can stop by itself, as its image's main program ends, while the agent thinks. Before
the agent's first action that is not the agent's doing: no verdict."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym
from deepgym.agents.base import Budget
from deepgym.agents.episode import Episode
from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.docker import DockerContainer
from deepgym.session import SandboxBackend, Session
from tests.live_providers import needs_live
from tests.test_sandboxes import _USERS, FakeSandbox
from tests.test_traces_agents import make_trace

BASH = Action(action_type='bash', content='echo yes > answer.txt')
CODE = Action(action_type='code', content='print(1)')
FILE = Action(action_type='write_file', path='answer.txt', content='yes')
WAIT = Action(action_type='wait', amount=1)
DONE = Action(action_type='done')
ENDED = 'Container X stopped before the agent did anything.'


class _Box(FakeSandbox):
    """A container that has *stopped* or not, and counts how often it was *asked*, which takes
    12 s of its own clock *now*."""

    stopped, asked, now = False, 0, 0.0

    def check_runs(self) -> None:
        self.asked += 1
        self.now += 12
        if self.stopped:
            raise SandboxUnreachableError(ENDED)

    def exec(self, command: str, **kwargs: object) -> ExecResult:
        self._refuse()
        return super().exec(command, **kwargs)

    def upload(self, content: bytes, path: str) -> None:
        self._refuse()
        super().upload(content, path)

    def _refuse(self) -> None:
        if self.stopped:
            raise SandboxDiedError('Container X stopped')


class _Desktop(SandboxBackend):
    """A container with a screen, so that its agent may wait before it does anything."""

    def start_desktop(self) -> None:
        pass

    def screenshot(self, timeout: float | None = None) -> str:
        return ''


@pytest.fixture
def box() -> _Box:
    return _Box(True, [_USERS])


@pytest.fixture
def session(box: _Box) -> Session:
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1.0)')
    session = Session(env, SandboxBackend(box))
    session.start()
    return session


@pytest.mark.parametrize(
    'first', [BASH, CODE, FILE, DONE], ids=['bash', 'code', 'write_file', 'done']
)
def test_there_is_no_verdict(box: _Box, session: Session, first: Action) -> None:
    box.stopped = True

    with pytest.raises(SandboxUnreachableError):
        session.step(first)

    result = session.score()
    assert (result.has_verdict, result.error_type, result.output) == (False, 'sandbox_error', ENDED)


@pytest.mark.parametrize('first', [BASH, FILE], ids=['bash', 'write_file'])
def test_after_it_is_the_agents_zero(box: _Box, session: Session, first: Action) -> None:
    session.step(first)
    box.stopped = True

    with pytest.raises(SandboxDiedError):
        session.step(BASH)

    assert session.score().error_type == 'policy_sandbox_failure'


def test_after_it_a_done_ends_with_the_agents_zero(box: _Box, session: Session) -> None:
    session.step(BASH)
    box.stopped = True
    session.step(DONE)

    assert session.score().error_type == 'policy_sandbox_failure'


@pytest.mark.parametrize('actions', [[BASH, CODE, DONE], [DONE]], ids=['commands', 'done'])
def test_the_container_is_asked_once(box: _Box, session: Session, actions: list[Action]) -> None:
    for action in actions:
        session.step(action)

    assert box.asked == 1


@pytest.mark.parametrize('traced', [False, True], ids=['session', 'traced'])
@pytest.mark.parametrize('waits', [0, 2])
def test_asking_it_takes_none_of_the_agents_time(
    box: _Box, waits: int, traced: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither of its step's nor of its run's, however often it is asked."""
    settings = {'desktop': True, 'allowed_actions': {'bash', 'wait'}}
    session = make_trace(tmp_path / 'trace.jsonl', _Desktop(box), **settings)
    session.start()
    clock = SimpleNamespace(monotonic=lambda: box.now, sleep=lambda seconds: None)
    monkeypatch.setattr('deepgym.session.time', clock)
    monkeypatch.setattr('deepgym.agents.base.time', clock)
    episode = Episode(
        session if traced else session._session, Budget(max_seconds=10), 'system', 'task'
    )

    for action in [WAIT] * waits + [BASH]:
        episode.act(action)

    assert (box.asked, episode.tracker.remaining_seconds) == (waits + 1, 10)


@pytest.mark.xdist_group('live-containers')
@pytest.mark.parametrize(
    'first', [pytest.param(action, marks=needs_live('docker')) for action in (BASH, DONE)]
)
def test_an_agent_that_thinks_for_longer_than_its_container_runs(
    tmp_path: Path, first: Action
) -> None:
    (tmp_path / 'Dockerfile').write_text(
        'FROM python:3.12-slim\nENTRYPOINT ["sh", "-c", "sleep 3"]\n'
    )
    env = MultiTurnEnvironment(
        task='t', image=DockerContainer.build(tmp_path), final_verifier_code='print(1.0)'
    )

    def agent(seen: object) -> Action:
        time.sleep(5)
        return first

    _, result = DeepGym(mode='docker').run_episode(env, agent)

    assert not result.has_verdict
    assert 'stopped before the agent did anything. Its main program was the' in result.output
