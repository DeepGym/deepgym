"""A session's verifier that is killed before it reads anything of the agent's. If its sandbox went
with it, that is the agent's judged 0, once a command of the agent's ran there. Else there is no
verdict."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError, VerifierError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from deepgym.sandboxes.docker.sandbox import DockerContainer
from deepgym.session import SandboxBackend, Session
from tests.live_providers import needs_live
from tests.test_sandboxes import _USERS, FakeSandbox

BASH = Action(action_type='bash', content='echo yes > answer.txt')
DONE = Action(action_type='done')
_LIVE = needs_live('docker')
GONE = SandboxDiedError('Container X stopped: its main program ended')


class _Box(FakeSandbox):
    """A sandbox that kills each verifier. What a command after that does is *then*: it raises, or
    ends with that exit code."""

    def __init__(self, then: Exception | int) -> None:
        super().__init__(True, [_USERS])
        self._then, self._killed = then, False

    def exec(self, command: str, **kwargs: object) -> ExecResult:
        if self._killed and isinstance(self._then, Exception):
            raise self._then
        if self._killed:
            return ExecResult(self._then, '')
        if 'deepgym-stderr-' in command:
            self._killed = True
            return ExecResult(137, 'started')
        return super().exec(command, **kwargs)


@pytest.fixture(params=['final', 'step'])
def verifier(request: pytest.FixtureRequest) -> dict[str, str]:
    """An environment's only verifier: its final one or the one of each step."""
    return {f'{request.param}_verifier_code': 'print(1.0)'}


def _session(box: _Box, verifier: dict[str, str]) -> Session:
    return Session(MultiTurnEnvironment(task='t', **verifier), SandboxBackend(box))


def test_its_sandbox_went_with_it(verifier: dict[str, str]) -> None:
    with _session(_Box(GONE), verifier) as session:
        session.start()
        if 'step_verifier_code' in verifier:
            with pytest.raises(SandboxDiedError):
                session.step(BASH)
        else:
            session.step(BASH)
        result = session.score()

    assert (result.score, result.has_verdict) == (0.0, True)
    assert (result.error_type, result.output) == ('policy_sandbox_failure', str(GONE))


@pytest.mark.parametrize(
    ('then', 'action'),
    [
        (0, BASH),
        (126, BASH),
        (SandboxUnreachableError('docker cannot list containers'), BASH),
        (SandboxTimeoutError('command exceeded 30s'), BASH),
        (GONE, DONE),
    ],
    ids=['it lives', 'it starts nothing', 'nobody can tell', 'no answer', 'the agent ran nothing'],
)
def test_else_there_is_no_verdict(
    verifier: dict[str, str], then: Exception | int, action: Action
) -> None:
    with _session(_Box(then), verifier) as session:
        session.start()
        with pytest.raises(VerifierError):
            session.step(action)
            session.score()
        if session.failed_result:
            assert not session.failed_result.has_verdict


@pytest.mark.xdist_group('live-containers')
@pytest.mark.parametrize(
    ('verifier_code', 'error_types'),
    [
        pytest.param('tell()\ntime.sleep(9)', {'policy_sandbox_failure'}, marks=_LIVE),
        pytest.param(
            # Docker can still list a container whose main program has just ended. Then only the
            # verifier is known to be gone, which is no less the agent's judged 0 after it read.
            'open("answer.txt")\ntell()\ntime.sleep(9)',
            {'policy_sandbox_failure', 'solution_error'},
            marks=_LIVE,
        ),
    ],
    ids=['before it reads', 'after it read'],
)
def test_a_program_of_the_agents_ends_its_container(
    tmp_path: Path, verifier_code: str, error_types: set[str]
) -> None:
    main = 'until [ -e /tmp/end ]; do sleep 0.1; done'
    (tmp_path / 'Dockerfile').write_text(
        f'FROM python:3.12-slim\nENTRYPOINT ["sh", "-c", "{main}"]\n'
    )
    env = MultiTurnEnvironment(
        task='t',
        image=DockerContainer.build(tmp_path),
        final_verifier_code='import time\ndef tell():\n    open("/tmp/grading", "w")\n'
        + verifier_code,
    )
    waits = 'until [ -e /tmp/grading ]; do sleep 0.1; done; touch /tmp/end'
    left = Action(action_type='bash', content=f'touch answer.txt; ({waits}) > /dev/null 2>&1 &')
    actions = iter([left, DONE])

    _, result = DeepGym(mode='docker').run_episode(env, lambda seen: next(actions))

    assert (result.score, result.has_verdict) == (0.0, True)
    assert result.error_type in error_types
