"""When a run gets no verdict, QA asks the sandbox provider whether it works. If not, the gym is
inconclusive and nothing else of it is run. If so, the run is made once more. A bug still raises."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import PolicyProviderError, SandboxError, VerifierError
from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult, Trajectory
from deepgym.qa import QAOptions, replay_episode, run_qa
from deepgym.qa.old_code import BEFORE_FIX
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QAReport
from tests.e2b_image_support import Registry, stub_registry  # noqa: F401
from tests.provider_outages import (  # noqa: F401
    CLIENTS,
    DOWN,
    SAID,
    Provider,
    client_error,
    no_sandbox,
    provider_fixture,
    qa,
    reports_fixture,
)
from tests.repeated_credentials import Repeated, repeated_fixture  # noqa: F401
from tests.test_factory import _cli
from tests.test_harbor_constants import _task
from tests.test_qa import _RIGHT, _client
from tests.test_qa_no_verdict import _judged

_BUGS: dict[str, Callable[[pytest.MonkeyPatch], Exception]] = {
    'a wrong argument': lambda patch: TypeError("open() got an unexpected argument 'egress'"),
    'a missing name': lambda patch: KeyError('image'),
    'a file': lambda patch: PermissionError(13, 'Permission denied'),
    'a call that e2b refuses': lambda patch: client_error(
        patch, 'e2b.exceptions', 'InvalidArgumentException'
    ),
}

_FIRST = {'function': 6, 'script': 6, 'repo-patch': 4, 'multi-turn': 1}
"""How many sandboxes a gym asks for before anything is judged: one for the first replay of a
multi-turn reference, else one for each run of the reference's batch, which holds the empty answer
and any stub too."""


@pytest.fixture
def saved(reports: Path) -> Callable[[], list[QAReport]]:
    """The reports that the commands saved, by gym."""
    return lambda: [
        QAReport.model_validate_json(path.read_text()) for path in sorted(reports.glob('*.json'))
    ]


@pytest.mark.parametrize('client', CLIENTS.values(), ids=CLIENTS)
@pytest.mark.parametrize('kind', KINDS)
def test_a_gym_stops_at_its_first_runs(
    kind: str,
    client: Callable[[pytest.MonkeyPatch], Exception],
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = no_sandbox(monkeypatch, client(monkeypatch))
    gym = scaffold('gym', kind, tmp_path)
    if kind == 'function':  # graded on its own, once the controls are through
        (gym / BEFORE_FIX).write_text('def to_cents(amount):\n    return 0\n')

    assert _cli('qa', str(gym), '--mode', 'e2b') == 2

    assert provider.asked == _FIRST[kind] + 1  # the last one a plain sandbox
    (report,) = saved()
    (check,) = report.checks
    assert (report.status, check.name, check.status) == (
        'inconclusive',
        'reference_passes',
        'inconclusive',
    )
    assert check.reason is not None and check.reason.endswith(SAID) and SAID in check.details
    assert check.details.startswith('nothing was judged, for want of a sandbox: E2B ')
    assert report.outage is not None and report.outage.why == check.reason
    assert report.outage.at == report.created_at and not report.decided


@pytest.mark.parametrize('kind', ['function', 'repo-patch', 'multi-turn'])
def test_a_lost_request_costs_a_question(
    kind: str, provider: Provider, saved: Callable[[], list[QAReport]], tmp_path: Path
) -> None:
    """The provider works, so the run is made once more, whichever it was."""
    gym = scaffold('gym', kind, tmp_path)
    assert qa(gym) == 0
    runs = provider.requests

    for lost in (1, runs // 2, runs):
        provider.requests = provider.asked = 0
        provider.loses = {lost}
        assert (qa(gym), provider.asked, provider.requests) == (0, 1, runs + 1)

    (report,) = saved()
    assert report.passed and report.outage is None


def test_an_episode_lost_on_the_way_is_played_again_from_its_start() -> None:
    played: list[list[Action]] = []

    class Client:
        backend = 'docker'

        def try_provider(self, env: object) -> None:
            """It works."""

        def run_episode(self, env: object, agent: Callable[[object], Action]) -> tuple:
            played.append([agent(None) for _ in range(2 + len(played))])
            if len(played) == 1:
                raise DOWN
            return Trajectory(steps=[]), _judged(1)

    planned = [Action(content=content) for content in 'abc']
    left = iter(planned)

    _, result = QAClient(Client()).run_episode(MultiTurnEnvironment(task='t'), lambda _: next(left))

    assert result.passed and played == [planned[:2], planned]


def test_what_a_gym_does_itself_is_its_own(
    provider: Provider, saved: Callable[[], list[QAReport]], tmp_path: Path
) -> None:
    """A run that is lost again while the provider still works is the gym's to show, so QA goes on.
    It asks no more before a run was judged."""
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    runs = provider.requests
    provider.requests = provider.asked = 0
    provider.gyms['gym'] = [SandboxError('no such image')] * 100

    assert qa(gym) == 2

    first = _FIRST['function'] - 3  # one run of the reference
    # No answer looks around where the reference does not pass.
    assert (provider.asked, provider.requests) == (2, runs - 1 + first)
    (report,) = saved()
    assert report.outage is None and len(report.checks) > 1
    assert report.checks[0].reason == 'no such image'


@pytest.mark.parametrize(('kind', 'after'), [('function', 5), ('multi-turn', 2)])
def test_the_provider_is_asked_again_once_a_run_was_judged(
    kind: str,
    after: int,
    provider: Provider,
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
) -> None:
    """One request is lost, and soon after it all of them."""
    provider.loses = {1}
    provider.fails, provider.after = DOWN, after

    assert (qa(scaffold('gym', kind, tmp_path)), provider.asked) == (2, 2)

    (report,) = saved()
    assert report.checks[0].name == 'reference_passes' and report.checks[0].passed
    assert report.checks[-1].status == 'inconclusive'
    assert report.outage is not None and report.outage.why == str(DOWN)


def test_a_verifier_that_breaks_is_not_run_again(
    provider: Provider, saved: Callable[[], list[QAReport]], tmp_path: Path
) -> None:
    """Only a sandbox can be lost on the way. The provider is asked all the same."""
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    runs, provider.requests = provider.requests, 0
    provider.gyms['gym'] = [VerifierError('it printed no verdict')] * 100

    # No answer looks around where the reference does not pass.
    assert (qa(gym), provider.asked, provider.requests) == (2, 1, runs - 1)


def test_an_error_that_says_nothing_is_an_outage_too(
    provider: Provider, saved: Callable[[], list[QAReport]], tmp_path: Path
) -> None:
    provider.fails = httpx.ReadTimeout('')

    assert (qa(scaffold('gym', 'function', tmp_path)), provider.asked) == (2, 1)

    (report,) = saved()
    assert report.outage is not None and report.outage.why == 'ReadTimeout'


def test_a_run_lost_on_this_machine_asks_nobody(
    provider: Provider,
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that this machine could not judge is not made again there."""
    monkeypatch.setattr(DeepGym, 'backend', property(lambda dg: 'local'))
    provider.loses = {1}

    assert (qa(scaffold('gym', 'function', tmp_path)), provider.asked) == (2, 0)

    (report,) = saved()
    assert report.outage is None and report.status == 'inconclusive'


def test_an_outage_ends_whatever_costs(
    provider: Provider, saved: Callable[[], list[QAReport]], tmp_path: Path
) -> None:
    """No later run asks for a sandbox, and no model for answers to grade."""
    asked: list[object] = []
    provider.fails, provider.after = DOWN, 5
    options = QAOptions(reruns=0, mutants=True, client=_client([_RIGHT], asked), samples=2)

    report = run_qa(scaffold('gym', 'function', tmp_path), DeepGym(mode='local'), options)

    assert provider.requests == 6 and not asked and report.outage is not None
    open_ones = [check for check in report.checks if check.status == 'inconclusive']
    assert open_ones and all(SAID in check.details for check in open_ones)


@pytest.mark.parametrize(
    ('showed', 'after', 'code'),
    [
        ('a reference that fails', 6, 1),
        ('a run lost twice', 6, 2),  # of the first batch, which is three runs, and made once more
        # Its first runs had a sandbox each. Then only QA's question finds that the provider fails.
        ('a verifier that breaks', 3, 2),
    ],
)
def test_an_outage_hides_nothing_that_the_gym_showed_before(
    showed: str,
    after: int,
    code: int,
    provider: Provider,
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    assert qa(gym) == 0
    provider.requests = 0
    if showed == 'a run lost twice':
        provider.loses = {1, 4}
    elif showed == 'a verifier that breaks':
        _break(gym)
    else:
        verifier = gym / 'verifier.py'
        failing = verifier.read_text().replace('return result(', 'return 0.0 and result(')
        verifier.write_text(failing)
    provider.fails, provider.after = DOWN, after

    assert qa(gym) == code

    (report,) = saved()
    assert report.outage is None and report.status != 'pass' and len(report.checks) > 1


def _break(gym: Path) -> None:
    """Have the verifier of *gym* read a name that is not there."""
    verifier, future = gym / 'verifier.py', 'from __future__ import annotations\n'
    source = verifier.read_text().replace(future, '')
    verifier.write_text(f'{future}\nno_such_name\n{source}')


@pytest.mark.parametrize('after', [4, 3], ids=['at the question', 'at its last run'])
def test_nor_does_check(
    after: int, provider: Provider, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It runs the reference twice, and two other answers."""
    gym = scaffold('gym', 'function', tmp_path)
    _break(gym)
    provider.fails, provider.after = DOWN, after

    assert _cli('check', str(gym), '--mode', 'local') != 0

    out = capsys.readouterr().out
    assert 'no_such_name' in out and 'for want of a sandbox' not in out


def test_a_harbor_task_stops_there_too(
    registry: Registry,  # noqa: F811
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _task(tmp_path, {'decisions': [True, False]}).path
    provider = no_sandbox(monkeypatch, httpx.ConnectError(SAID))

    assert _cli('qa', str(task), '--mode', 'e2b', '--reruns', '0') == 2

    assert provider.asked == 3  # its reference and the empty answer, then a plain sandbox
    (report,) = saved()
    assert [check.name for check in report.checks] == ['reference_passes']
    assert report.outage is not None and report.outage.why == f'E2B failed: {SAID}'


def test_a_replay_is_never_charged_with_the_providers_failure(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A policy that acted is, with a judged 0. In QA no policy acts."""

    def fail(env: MultiTurnEnvironment) -> None:
        raise PolicyProviderError('the click was lost', 'desktop_action_failure')

    monkeypatch.setattr(local_dg, 'session', fail)
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1)')

    _, result = replay_episode(env, [], local_dg)

    assert not result.has_verdict and result.output == 'the click was lost'


@pytest.mark.parametrize('kind', KINDS)
def test_no_credential_is_kept_of_it(
    kind: str,
    repeated: Repeated,
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    no_sandbox(monkeypatch, httpx.ConnectError(repeated.said))

    assert _cli('qa', str(scaffold('gym', kind, tmp_path)), '--mode', 'e2b') == 2

    (report,) = saved()
    outage = report.outage
    assert outage is not None and repeated.hidden_in(outage.why)
    assert repeated.hidden_in(report.model_dump_json())
    # A page cleans what a file holds, whoever wrote it.
    written = report.model_copy(update={'outage': outage.model_copy(update={'why': repeated.said})})
    shown = written.redacted().outage
    assert shown is not None and repeated.hidden_in(shown.why)
    assert repeated.hidden_in(capsys.readouterr().out)
    assert repeated.credential not in caplog.text


@pytest.mark.parametrize('kind', KINDS)
def test_check_stops_there_too(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    no_sandbox(monkeypatch, httpx.ConnectError(SAID))

    assert _cli('check', str(scaffold('gym', kind, tmp_path)), '--mode', 'e2b') == 2

    out = capsys.readouterr().out
    assert 'result: INCONCLUSIVE' in out and SAID in out
    assert 'reference_passes' in out and 'empty_fails' not in out


@pytest.mark.parametrize('bug', _BUGS.values(), ids=_BUGS)
@pytest.mark.parametrize('kind', KINDS)
def test_a_bug_still_raises(
    kind: str,
    bug: Callable[[pytest.MonkeyPatch], Exception],
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = bug(monkeypatch)
    no_sandbox(monkeypatch, error)

    assert _cli('qa', str(scaffold('gym', kind, tmp_path)), '--mode', 'e2b') == 1

    assert f'Error: {error}' in capsys.readouterr().err and saved() == []


def _harbor_task_that_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Harbor task with a JSON answer, whose reference passes and any other answer gets 0."""

    def judge(dg: DeepGym, env: Environment, answer: str, **kwargs: object) -> RunResult:
        score = float(answer == env.reference_solution)
        return _judged(score).model_copy(update={'metrics': {'agent_exit_code': 0}})

    monkeypatch.setattr(DeepGym, 'run', judge)
    return _task(tmp_path, {'decisions': [True, False]}).path


@pytest.mark.parametrize('client', CLIENTS.values(), ids=CLIENTS)
def test_a_provider_that_fails_once_the_reference_passed(
    client: Callable[[pytest.MonkeyPatch], Exception],
    saved: Callable[[], list[QAReport]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its answer files are read in a sandbox that no batch asks for."""
    task = _harbor_task_that_passes(tmp_path, monkeypatch)
    no_sandbox(monkeypatch, client(monkeypatch))

    assert _cli('qa', str(task), '--mode', 'e2b', '--reruns', '0') == 2

    (report,) = saved()
    checks = {check.name: check for check in report.checks}
    assert checks['reference_passes'].status == checks['empty_fails'].status == 'pass'
    constant = checks['constant_answers']
    assert constant.status == 'inconclusive' and (constant.reason or '').endswith(SAID)
    assert report.outage is not None and report.outage.why == constant.reason


def test_a_bug_still_raises_once_the_reference_passed(
    saved: Callable[[], list[QAReport]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _harbor_task_that_passes(tmp_path, monkeypatch)
    no_sandbox(monkeypatch, TypeError('a wrong argument'))

    assert _cli('qa', str(task), '--mode', 'e2b', '--reruns', '0') == 1
    assert saved() == []


@pytest.mark.parametrize('kind', KINDS)
def test_a_verifier_with_a_bug_is_named_as_the_cause(
    kind: str, saved: Callable[[], list[QAReport]], tmp_path: Path
) -> None:
    verifier = scaffold('gym', kind, tmp_path) / 'verifier.py'
    future = 'from __future__ import annotations\n'
    source = verifier.read_text().replace(future, '')
    verifier.write_text(f'{future}\nlen(5)  # a TypeError as it is imported\n{source}')

    assert _cli('qa', str(verifier.parent), '--mode', 'local', '--reruns', '0') == 2

    (report,) = saved()
    why = "The verifier's own code raised an error, so it judged nothing"
    assert report.checks[0].reason == why and len(report.checks) > 1
    assert report.outage is None
