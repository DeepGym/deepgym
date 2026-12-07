"""The grader's own failures in a Windows session (``GraderSetupError``): it can't set itself
up (its users script, its sealed PATH, its root probe) or prepare the empty work directory,
all before the archive reaches it, its image lacks a command, or its python3 can't check an
archive's headers. None is the agent's doing, so every caller gives none a verdict: the
session's own rule (``failure_result``), verl's tool and ``deepgym screen``."""

import asyncio
from pathlib import Path

import pytest

from deepgym import Action, screen_runner
from deepgym.agents import AgentResult, Budget
from deepgym.models import Observation
from deepgym.session import GraderSetupError, GraderSetupTimeoutError, Session, failure_result
from deepgym.traces import load_trace
from deepgym.workdir_unpack import SETUP_EXIT
from tests.test_integrations_verl_tool import verl  # noqa: F401 - the stand-in verl
from tests.test_windows_session import BAD_GATEWAY, UNPACK, _env
from tests.test_windows_verdicts import _grader_fails
from tests.windows_stand_in import ARCHIVE, windows_client

daytona = pytest.importorskip('daytona')

PREPARE = '&& chown dgagent: '  # the grader making the empty work directory, archive untouched
SETTING_UP = {  # the grader setting itself up, before anything of the agent's reaches it
    'its users script failing': ('useradd', (1, 'useradd: cannot lock /etc/passwd')),
    'its PATH not sealed': ('root would run what others can change', (0, 'not sealed')),
    'its root probe failing': ('mktemp -d', (1, 'sh: mktemp: not found')),  # twice: refused
}
NO_PYTHON = (UNPACK, (127, 'python3: not found'))
OWN_FAILURES = {  # what the grader is given, what score() raises, and its error_type
    **{name: (failure, GraderSetupError, 'sandbox_error') for name, failure in SETTING_UP.items()},
    'no python3 in the grader': (NO_PYTHON, GraderSetupError, 'sandbox_error'),
    'its python3 not runnable': (
        (UNPACK, (126, 'python3: Permission denied')), GraderSetupError, 'sandbox_error'),
    'a python3 that cannot check headers': (
        (UNPACK, (SETUP_EXIT, "this Python's tarfile doesn't apply the header checks")),
        GraderSetupError, 'sandbox_error'),
    'prepare failed': ((PREPARE, (1, 'Read-only file system')), GraderSetupError, 'sandbox_error'),
    'a 502 under it': ((PREPARE, BAD_GATEWAY), GraderSetupError, 'sandbox_error'),
    'it timing out': (
        (PREPARE, daytona.DaytonaProcessExecutionTimeoutError('timed out')),
        GraderSetupTimeoutError, 'timeout'),
}  # fmt: skip
CALLERS = {  # through verl and deepgym screen too, with the reason screen records
    **dict.fromkeys(SETTING_UP, 'sandbox_error'),
    'no python3 in the grader': 'sandbox_error',
    'a 502 under it': 'provider_error',  # the provider's failure, chained, stays visible
}
CLICK = Action(action_type='click', x=5, y=6)


@pytest.mark.parametrize('failure', list(OWN_FAILURES))
def test_the_session_raises_it_and_its_rule_gives_it_no_verdict(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    (needle, answer), raised_as, kind = OWN_FAILURES[failure]
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(CLICK)
        _grader_fails(client, needle, answer)
        with pytest.raises(GraderSetupError) as raised:
            session.score()
    result = failure_result(raised.value, session.sandbox_id)

    assert (type(raised.value), result.has_verdict, result.error_type) == (raised_as, False, kind)


def test_a_grader_whose_preparation_fails_never_gets_the_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dg, client = windows_client(monkeypatch)
    with dg.session(_env()) as session:
        session.start()
        session.step(CLICK)
        _grader_fails(client, *OWN_FAILURES['prepare failed'][0])
        with pytest.raises(GraderSetupError):
            session.score()

    assert client.boxes[0].files[ARCHIVE] not in client.grader.uploads.values()


@pytest.mark.parametrize('failure', list(CALLERS))
def test_verls_tool_gives_it_no_verdict(
    verl: object,  # noqa: F811 - the fixture imported above
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    tool = verl.DeepGymSessionTool({'environment': 'x', 'mode': 'local'}, None)
    dg, client = windows_client(monkeypatch)
    session = dg.session(_env())
    session.start()
    session.step(CLICK)
    _grader_fails(client, *OWN_FAILURES[failure][0])
    tool._sessions['episode'] = session
    result = asyncio.run(tool.finish('episode', score=True))

    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


@pytest.mark.parametrize(('failure', 'reason'), list(CALLERS.items()))
def test_deepgym_screen_counts_it_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, reason: str
) -> None:
    class ClickOnce:
        def run(
            self, session: Session, initial: Observation, *, task: str, budget: Budget
        ) -> AgentResult:
            session.step(CLICK)
            return AgentResult(trajectory=session.trajectory, termination_reason='completed')

    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    monkeypatch.setattr(screen_runner, 'session_agent', lambda *args, **kwargs: ClickOnce())
    dg, client = windows_client(monkeypatch)
    _grader_fails(client, *OWN_FAILURES[failure][0])
    attempt = screen_runner.make_runner(dg, 'openai-computer')(_env(), 'test', 1)
    trace = load_trace(tmp_path / f'{attempt.trace_id}.jsonl')

    assert (attempt.score, attempt.reason) == (None, reason)
    assert trace.error.startswith(f'{GraderSetupError.__name__}: '), trace.error
