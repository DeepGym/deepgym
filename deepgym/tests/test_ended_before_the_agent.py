"""A container can stop by itself, as its image's main program ends, while the agent thinks. Before
the agent's first action that is not the agent's doing: no verdict."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.docker import DockerContainer
from deepgym.session import SandboxBackend, Session
from tests.live_providers import needs_live
from tests.test_sandboxes import _USERS, FakeSandbox

BASH = Action(action_type='bash', content='echo yes > answer.txt')
CODE = Action(action_type='code', content='print(1)')
FILE = Action(action_type='write_file', path='answer.txt', content='yes')
DONE = Action(action_type='done')
ENDED = 'Container X stopped before the agent did anything.'


class _Box(FakeSandbox):
    """A container that has *stopped* or not, and counts how often it was *asked*."""

    stopped, asked = False, 0

    def check_runs(self) -> None:
        self.asked += 1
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


@pytest.fixture
def box() -> _Box:
    return _Box(True, [_USERS])


@pytest.fixture
def session(box: _Box) -> Session:
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1.0)')
    session = Session(env, SandboxBackend(box))
    session.start()
    return session


@pytest.mark.parametrize('first', [BASH, CODE, FILE], ids=['bash', 'code', 'write_file'])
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


@pytest.mark.parametrize(
    ('actions', 'asked'), [([BASH, CODE, BASH], 1), ([DONE], 0)], ids=['commands', 'done']
)
def test_the_container_is_asked_once(
    box: _Box, session: Session, actions: list[Action], asked: int
) -> None:
    for action in actions:
        session.step(action)

    assert box.asked == asked


@pytest.mark.xdist_group('live-containers')
@pytest.mark.parametrize('thinks', [pytest.param(5, marks=needs_live('docker'))])
def test_an_agent_that_thinks_for_longer_than_its_container_runs(
    tmp_path: Path, thinks: float
) -> None:
    (tmp_path / 'Dockerfile').write_text(
        'FROM python:3.12-slim\nENTRYPOINT ["sh", "-c", "sleep 3"]\n'
    )
    env = MultiTurnEnvironment(
        task='t', image=DockerContainer.build(tmp_path), final_verifier_code='print(1.0)'
    )

    def agent(seen: object) -> Action:
        time.sleep(thinks)
        return BASH

    _, result = DeepGym(mode='docker').run_episode(env, agent)

    assert not result.has_verdict
    assert 'stopped before the agent did anything. Its main program was the' in result.output
