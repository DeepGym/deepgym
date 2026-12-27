"""``deepgym check`` on a gym that could not run: inconclusive, exit 2, never a failure."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import ComputerUseEnvironment
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError
from deepgym.factory.check import check_env, protocol_check
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, CaseResult, MultiTurnEnvironment, RunResult
from deepgym.qa import replay_episode
from deepgym.sandboxes import ExecResult
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    RUN_TESTS,
    check_command,
    e2b_fixture,
    stub_registry,
)
from tests.test_e2b_desktop import Desktop, desktop  # noqa: F401
from tests.test_factory import _cli, _result
from tests.test_qa_no_verdict import _LOST, _down
from tests.test_qa_slow_machine import slow_from
from tests.test_sandboxes import FakeSandbox

_GOOD = _result(score=1.0, passed=True, exit_code=0, cases=[CaseResult(id='a', passed=True)])
_BARE = _result(score=1.0, passed=True, exit_code=0)
_SILENT = _result(cases=[CaseResult(id='b', passed=False)])
_TOLD = _result(cases=[CaseResult(id='b', passed=False, error='expected 29, got 28')])
_BROKEN = _result(error_type='verifier_error', output='Verifier did not produce valid JSON')
_DROPPED = _result(error_type='desktop_action_failure', output='the click was lost')
_RAISED = _result(error_type='runtime_error', exit_code=2, output='NameError: limit')
_SLOW = _result(error_type='solution_timeout', output='The run exceeded 30s')


@pytest.mark.parametrize('kind', ['function', 'script', 'repo-patch', 'multi-turn'])
def test_a_gym_whose_sandbox_never_starts_is_inconclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    monkeypatch.setattr(DeepGym, 'run', _down)
    monkeypatch.setattr(DeepGym, 'session', _down)

    checks = {check.name: check for check in check_env(gym, DeepGym(mode='local'))}

    assert not [check for check in checks.values() if check.status == 'fail']
    assert checks['protocol'].status == 'inconclusive'
    assert 'got no verdict (sandbox_error)' in checks['protocol'].details
    assert _cli('check', str(gym)) == 2
    assert 'result: INCONCLUSIVE' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('results', 'status', 'said'),
    [
        ([_LOST, _LOST, _LOST], 'inconclusive', '3 of 3 runs got no verdict (sandbox_error)'),
        ([_GOOD, _GOOD, _LOST], 'inconclusive', '1 of 3 runs got no verdict (sandbox_error)'),
        (
            [_GOOD, _DROPPED, _LOST],
            'inconclusive',
            '2 of 3 runs got no verdict (desktop_action_failure, sandbox_error)',
        ),
        # What a judged run shows is wrong stays wrong, whatever became of the others.
        ([_LOST, _GOOD, _SILENT], 'fail', 'failed cases without a reason: b'),
        ([_LOST, _GOOD, _BROKEN], 'fail', 'verifier output breaks the protocol'),
        ([_BARE, _LOST, _TOLD], 'fail', 'the reference run reports no per-case results'),
        ([_GOOD, _GOOD, _TOLD], 'pass', '1 cases per run; every failed case says why'),
        # A verifier that breaks by itself on every run is broken. On some, that is not sure.
        ([_RAISED, _RAISED, _RAISED], 'fail', "the verifier broke on every run: The verifier's"),
        ([_GOOD, _GOOD, _RAISED], 'inconclusive', '1 of 3 runs got no verdict (runtime_error)'),
        ([_RAISED, _LOST, _RAISED], 'inconclusive', '3 of 3 runs got no verdict'),
        # A reference that a slow machine stopped had no chance to report its cases.
        ([_SLOW, _GOOD, _TOLD], 'inconclusive', '1 of 3 runs got no verdict (solution_timeout)'),
        ([_GOOD, _GOOD, _SLOW], 'pass', '1 cases per run; every failed case says why'),
    ],
)
def test_the_protocol_check_judges_only_runs_with_a_verdict(
    results: list[RunResult], status: str, said: str
) -> None:
    check = protocol_check(results)

    assert check.status == status and check.details.startswith(said)


_BROKE = 'the verifier broke on every run'


@pytest.mark.parametrize(
    ('kind', 'line', 'said'),
    [
        ('function', 'limit = MAX_ITEMS', (_BROKE, "name 'MAX_ITEMS' is not defined")),
        ('multi-turn', 'limit = MAX_ITEMS', (_BROKE, "name 'MAX_ITEMS' is not defined")),
        ('function', 'import not_a_module', ('installed where it runs: not_a_module. ',)),
        ('multi-turn', 'import not_a_module', (_BROKE, "No module named 'not_a_module'")),
    ],
)
def test_a_verifier_that_raises_on_every_run_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str, line: str, said: tuple[str, ...]
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    source = (gym / 'verifier.py').read_text(encoding='utf-8')
    (gym / 'verifier.py').write_text(f'{line}\n{source}', encoding='utf-8')

    assert _cli('check', str(gym)) == 1

    failed = [line for line in capsys.readouterr().out.splitlines() if line.startswith('FAIL')]
    assert len(failed) == 1 and all(words in failed[0] for words in said), failed


def test_a_session_verifier_out_of_time_is_inconclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    slow_from(monkeypatch, 1)

    assert _cli('check', str(scaffold('gym', 'multi-turn', tmp_path))) == 2

    out = capsys.readouterr().out
    assert 'got no verdict (timeout)' in out and "the agent's fault" not in out


def test_a_step_verifier_out_of_time_is_no_broken_protocol(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It ends the episode with a result, so nothing is raised that could name the cause."""
    slow_from(monkeypatch, 1)
    env = MultiTurnEnvironment(task='t', step_verifier_code='0', final_verifier_code='0')

    _, result = replay_episode(env, [Action(action_type='bash', content='true')], local_dg)

    assert (result.has_verdict, result.error_type) == (False, 'timeout')
    assert protocol_check([result, result, result]).status == 'inconclusive'


def test_a_desktop_without_its_sdk_never_reads_as_a_broken_verifier(
    desktop: Desktop,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    dg, _, created = desktop
    for name in ('e2b_desktop', 'e2b_desktop.main'):
        monkeypatch.setitem(sys.modules, name, None)
    env = ComputerUseEnvironment(task='t', final_verifier_code='print(1)')

    _, result = replay_episode(env, [], dg)
    check = protocol_check([result, result, result])

    assert "pip install 'deepgym[e2b-desktop]'" in result.output and not created
    assert check.status == 'inconclusive', check.details


def test_a_harbor_task_whose_sandbox_dies_under_its_tests_is_inconclusive(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def open_dying(*args: object, **kwargs: object) -> FakeSandbox:
        box = e2b.open(*args, **kwargs)
        run = box.exec

        def exec_(command: str, **options: object) -> ExecResult:
            if RUN_TESTS in command:
                raise SandboxDiedError('the sandbox stopped')
            return run(command, **options)

        box.exec = exec_  # type: ignore[method-assign]
        return box

    monkeypatch.setattr('deepgym.core.open_sandbox', open_dying)

    assert check_command(monkeypatch, tmp_path) == 2

    summary, *reasons = capsys.readouterr().out.splitlines()
    assert summary == 'task: INCONCLUSIVE  reference -, empty -'
    assert 'policy_sandbox_failure' in reasons[0] and 'the sandbox stopped' in reasons[0]
