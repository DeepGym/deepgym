"""An error of DeepGym's own while it prepares a verifier gives no verdict. An error in a step or
the sandbox stays the agent's judged 0, and that 0 names the error."""

import logging
import re
import types
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import (
    SandboxDiedError,
    SandboxError,
    SandboxUnresponsiveError,
    VerifierError,
)
from deepgym.harbor.outcomes import failure_metrics
from deepgym.integrations.verl import _reward
from deepgym.models import AMBIGUOUS_FAULT_ERRORS, Action, MultiTurnEnvironment, RunResult
from deepgym.sandbox import failure_kind
from deepgym.sandboxes import ExecResult
from deepgym.session import LocalBackend, failure_result
from tests.test_harbor_test_exit import _RUN_TESTS, _graded
from tests.test_integrations_verl_tool import (
    ENV,
    WRITE_AND_FINISH,
    _rollout,
    verl,  # noqa: F401 - the stand-in verl
)

_STEP, _FINAL = 'print(0.5)  # step\n', f'{ENV.final_verifier_code}# final\n'
_ENV = ENV.model_copy(
    update={
        'allowed_actions': frozenset({'bash', 'write_file', 'done'}),
        'step_verifier_code': _STEP,
        'final_verifier_code': _FINAL,
    }
)
_WRITES = Action(action_type='bash', content='echo hello > out.txt')
_OWN = [
    SystemError('a fault'),
    TypeError('a bug'),
    RecursionError('too deep'),
    OSError(24, 'files'),
]
_MARKED = 'DeepGym scored 0 for a failed step or sandbox: '


def _marks(log: list[str]) -> list[str]:
    """The lines of *log* with it. Others come once in a process, or from a run of another test."""
    return [line for line in log if _MARKED in line]


@pytest.fixture
def unprepared(monkeypatch: pytest.MonkeyPatch) -> Callable[[str, BaseException], None]:
    """Let DeepGym fail with an error of its own when it prepares the verifier with a word."""
    from deepgym.session import guard_crashes as real

    def fail(word: str, error: BaseException) -> None:
        def guard(code: str, prelude: str) -> str:
            if f'# {word}' in code:
                raise error
            return real(code, prelude)

        monkeypatch.setattr('deepgym.session.guard_crashes', guard)

    return fail


@pytest.fixture
def rollout(
    verl: types.ModuleType,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> Callable[..., tuple[float, Mapping[str, float], list[int], list[str]]]:
    """Play the calls in verl's loop: the reward, its metrics, the mask and what the log says."""

    def play(
        calls: list[dict[str, str]] = WRITE_AND_FINISH, env: MultiTurnEnvironment = _ENV
    ) -> tuple[float, Mapping[str, float], list[int], list[str]]:
        monkeypatch.setattr(verl, 'load_environment', lambda name, variant=0: env)
        with caplog.at_level(logging.WARNING):
            _, output, _ = _rollout(verl, calls, use_v1=False)
        info = output.extra_fields['reward_extra_info']
        return output.reward_score, info, output.response_mask, caplog.messages

    return play


@pytest.mark.parametrize('error', _OWN, ids=lambda error: type(error).__name__)
@pytest.mark.parametrize('verifier', ['step', 'final'])
def test_a_verifier_that_deepgym_cannot_prepare_gives_no_verdict(
    unprepared: Callable[[str, BaseException], None], verifier: str, error: Exception
) -> None:
    unprepared(verifier, error)
    said = re.escape(f'Could not prepare the verifier: {type(error).__name__}: {error}')

    with DeepGym(mode='local').session(_ENV) as session:
        session.start()
        if verifier == 'step':
            with pytest.raises(VerifierError, match=said) as raised:
                session.step(_WRITES)
            result = session.score()
        else:
            session.step(_WRITES)
            with pytest.raises(VerifierError, match=said) as raised:
                session.score()
            result = failure_result(raised.value, 'box')

    assert raised.value.__cause__ is error
    assert (result.has_verdict, result.error_type) == (False, 'verifier_error')


@pytest.mark.parametrize('verifier', ['step_verifier_code', 'final_verifier_code'])
def test_a_verifier_that_no_file_can_hold_gives_no_verdict(verifier: str) -> None:
    broken = _ENV.model_copy(update={verifier: f'{getattr(_ENV, verifier)}# \ud800\n'})

    with DeepGym(mode='local').session(broken) as session:
        session.start()
        with pytest.raises(VerifierError, match='Could not prepare the verifier: UnicodeEncode'):
            session.step(_WRITES)
            session.score()


@pytest.mark.parametrize('verifier', ['step', 'final'])
def test_verl_keeps_a_rollout_out_whose_verifier_deepgym_cannot_prepare(
    rollout: Callable[..., Any], unprepared: Callable[[str, BaseException], None], verifier: str
) -> None:
    unprepared(verifier, SystemError('a fault'))

    _, info, mask, log = rollout()

    assert (info['error'], info['sandbox_failure'], mask) == (1.0, 0.0, [0, 0, 0])
    assert any('no verdict: VerifierError: Could not prepare' in line for line in log)


@pytest.mark.parametrize('verifier', ['step', 'final'])
def test_a_lack_of_memory_there_stays_a_judged_0(
    rollout: Callable[..., Any], unprepared: Callable[[str, BaseException], None], verifier: str
) -> None:
    """What the agent printed is in our memory."""
    unprepared(verifier, MemoryError('full'))

    reward, info, mask, log = rollout()

    assert (reward, info['error'], info['sandbox_failure'], mask) == (0.0, 0.0, 1.0, [1, 1, 1])
    assert f'{_MARKED}MemoryError: full' in log


def _cannot_run(backend: LocalBackend, command: str, *args: object) -> None:
    raise OSError(24, 'Too many open files')


@pytest.mark.parametrize(
    ('action', 'kind'),
    [
        (Action(action_type='bash', content='echo a\0b'), 'ValueError'),
        (Action(action_type='write_file', path='a.txt', content='\ud800'), 'UnicodeEncodeError'),
        (_WRITES, 'OSError'),
    ],
    ids=['a command it holds', 'a text it holds', 'a call into the sandbox'],
)
def test_an_error_with_the_agents_work_in_hand_stays_its_0_and_is_named(
    monkeypatch: pytest.MonkeyPatch, action: Action, kind: str
) -> None:
    with DeepGym(mode='local').session(_ENV) as session:
        session.start()
        if action is _WRITES:
            monkeypatch.setattr(LocalBackend, 'exec', _cannot_run)
        with pytest.raises(Exception, match=r'.') as raised:
            session.step(action)
        result = session.score()

    assert type(raised.value).__name__ == kind
    assert (result.score, result.has_verdict) == (0.0, True)
    assert (result.error_type, result.metrics) == ('policy_sandbox_failure', {'failure_kind': kind})


@pytest.mark.parametrize('place', ['verify', 'read'])
def test_an_error_once_the_verifier_was_sent_stays_a_0_that_verl_marks(
    rollout: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise SystemError('a fault')

    env = _ENV.model_copy(update={'step_verifier_code': ''})
    if place == 'verify':
        monkeypatch.setattr(LocalBackend, 'verify', fail)
    else:
        monkeypatch.setattr('deepgym.session.parse_verifier_output', fail)

    reward, info, mask, log = rollout(env=env)

    assert (reward, mask) == (0.0, [1, 1, 1])
    assert info == {
        'score': 0.0,
        'passed': 0.0,
        'error': 0.0,
        'sandbox_failure': 1.0,
        'invalid_actions': 0.0,
    }
    assert f'{_MARKED}SystemError: a fault' in log


@pytest.mark.parametrize('text', ['hello', 'bye'])
def test_a_score_that_the_verifier_gave_has_no_mark(rollout: Callable[..., Any], text: str) -> None:
    writes = {'action_type': 'bash', 'content': f'echo {text} > out.txt'}

    reward, info, _, log = rollout([writes, {'action_type': 'done'}])

    assert (reward, info['sandbox_failure']) == (float(text == 'hello'), 0.0)
    assert not _marks(log)


_DIED = {'failure_kind': 'SandboxDiedError'}


@pytest.mark.parametrize(
    ('error_type', 'metrics', 'marked'),
    [
        *((error_type, _DIED, True) for error_type in sorted(AMBIGUOUS_FAULT_ERRORS)),
        ('policy_sandbox_failure', {'tests_exit_code': 137}, True),  # The tests were killed.
        # A Harbor task's tests that came to their end and wrote no reward: a wrong answer.
        ('policy_sandbox_failure', {'tests_exit_code': 0}, False),
        ('policy_sandbox_failure', {'tests_exit_code': 1}, False),
        ('policy_sandbox_failure', {'tests_exit_code': 5}, False),
        ('solution_error', None, False),
        (None, None, False),
    ],
)
def test_a_single_answer_in_verl_has_the_mark_only_if_its_sandbox_may_have_failed(
    error_type: str | None,
    metrics: dict[str, Any] | None,
    marked: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = RunResult(
        score=0.0,
        passed=False,
        output='it stopped',
        stderr='',
        exit_code=1,
        execution_time_ms=0.0,
        sandbox_id='box',
        error_type=error_type,
        metrics=metrics,
    )

    assert _reward(result)['sandbox_failure'] == float(marked)
    named = 'SandboxDiedError' if metrics == _DIED else error_type
    assert _marks(caplog.messages) == [f'{_MARKED}{named}: it stopped'] * marked


@pytest.mark.parametrize('died', [False, True], ids=['a wrong answer', 'the sandbox died'])
def test_a_harbor_answer_has_the_mark_only_if_its_sandbox_failed(
    died: bool,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tests that fail and write no reward give the same error type as a sandbox that died."""

    def answer(command: str) -> ExecResult | None:
        if _RUN_TESTS not in command:
            return None
        if died:
            raise SandboxDiedError('stopped')
        return ExecResult(1, '1 failed')

    result, _ = _graded(local_dg, monkeypatch, 'none', answer)

    assert (result.score, result.error_type) == (0.0, 'policy_sandbox_failure')
    assert _reward(result)['sandbox_failure'] == float(died)
    assert len(_marks(caplog.messages)) == died


def test_a_broken_sandbox_keeps_its_name_also_as_a_cause() -> None:
    late = SandboxError('could not read the files')
    late.__cause__ = SandboxUnresponsiveError('no answer')

    assert failure_kind(late) == 'SandboxUnresponsiveError'
    assert failure_metrics('archive', late)['failure_kind'] == 'SandboxUnresponsiveError'
    assert failure_kind(SandboxDiedError('stopped')) == 'SandboxDiedError'
