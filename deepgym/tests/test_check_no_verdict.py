"""``deepgym check`` on a gym that could not run: inconclusive, exit 2, never a failure."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import ComputerUseEnvironment
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError, VerifierError
from deepgym.factory.check import check_env, protocol_check
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, CaseResult, MultiTurnEnvironment, RunResult
from deepgym.qa import replay_episode
from deepgym.sandbox import error_result, parse_verifier_output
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


def _ended(exit_code: int, stdout: str = '', stderr: str = '') -> RunResult:
    """The result of a verifier that ended with *exit_code* before it read the answer, and printed
    no result."""
    with pytest.raises(VerifierError) as said:
        parse_verifier_output(stdout, f'exit_code={exit_code} stderr: {stderr!r}')
    return error_result(said.value)


def _not_imported(*why: str) -> RunResult:
    """The result of a verifier that could not import something. A traceback names the first of
    *why* first, and the error itself is the last."""
    said = '\n'.join([f'Verifier error: {why[-1]}', 'Traceback (most recent call last):', *why])
    return _result(error_type='import_error', exit_code=2, output=said)


_GOOD = _result(score=1.0, passed=True, exit_code=0, cases=[CaseResult(id='a', passed=True)])
_BARE = _result(score=1.0, passed=True, exit_code=0)
_SILENT = _result(cases=[CaseResult(id='b', passed=False)])
_TOLD = _result(cases=[CaseResult(id='b', passed=False, error='expected 29, got 28')])
_BROKEN = _result(error_type='verifier_error', output='Verifier did not produce valid JSON')
_KILLED = _ended(137)
_DROPPED = _result(error_type='desktop_action_failure', output='the click was lost')
_RAISED = _result(error_type='runtime_error', exit_code=2, output='NameError: limit')
_SLOW = _result(error_type='solution_timeout', output='The run exceeded 30s')
_NO_MODULE = "ModuleNotFoundError: No module named 'deepgym_solution'"
_NO_NAME = "ImportError: cannot import name 'lod_solution' from 'deepgym_solution'"
_ITS_OWN = (
    'ImportError: deepgym_solution is unavailable'  # as gyms of 0.8.23 and before say of both
)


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
        # A verifier that was killed printed nothing for a reason of the machine's, perhaps.
        ([_GOOD, _GOOD, _KILLED], 'inconclusive', '1 of 3 runs got no verdict (verifier_error)'),
        ([_KILLED, _KILLED, _KILLED], 'inconclusive', '3 of 3 runs got no verdict'),
        ([_GOOD, _GOOD, _ended(-9)], 'inconclusive', '1 of 3 runs got no verdict'),
        ([_GOOD, _GOOD, _ended(1)], 'fail', 'verifier output breaks the protocol'),
        # What it printed itself is not taken for what it ended with.
        ([_GOOD, _GOOD, _ended(0, 'exit_code=-9')], 'fail', 'verifier output breaks'),
        ([_GOOD, _GOOD, _ended(0, 'it\'s" exit_code=-9 stderr: ')], 'fail', 'verifier output'),
        ([_GOOD, _GOOD, _ended(1, stderr=" exit_code=137 stderr: ''")], 'fail', 'verifier output'),
        ([_GOOD, _GOOD, _ended(-9, "it's exit_code=1 stderr: ''")], 'inconclusive', '1 of 3'),
        ([_GOOD, _GOOD, _ended(-9, '"it\'s"')], 'inconclusive', '1 of 3'),
        ([_GOOD, _GOOD, _TOLD], 'pass', '1 cases per run; every failed case says why'),
        # A verifier that breaks by itself on every run is broken. On some, that is not sure.
        ([_RAISED, _RAISED, _RAISED], 'fail', "the verifier broke on every run: The verifier's"),
        ([_GOOD, _GOOD, _RAISED], 'inconclusive', '1 of 3 runs got no verdict (runtime_error)'),
        ([_RAISED, _LOST, _RAISED], 'inconclusive', '3 of 3 runs got no verdict'),
        # Not every place has DeepGym's own module. That is no fault of the verifier's.
        ([_not_imported(_NO_MODULE)] * 3, 'inconclusive', '3 of 3 runs got no verdict'),
        ([_not_imported(_NO_MODULE, _ITS_OWN)] * 3, 'inconclusive', '3 of 3 runs got no'),
        ([_not_imported(_NO_NAME)] * 3, 'fail', 'the verifier broke on every run'),
        ([_not_imported(_NO_NAME, _ITS_OWN)] * 3, 'fail', 'the verifier broke on every run'),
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


_HIDDEN = (
    "import sys\n\nsys.path[:] = [path for path in sys.path if 'deepgym_runtime' not in path]\n"
)


@pytest.mark.parametrize('command', ['check', 'qa'])
@pytest.mark.parametrize(
    ('old', 'new', 'code', 'said'),
    [
        ('"""Final', f'{_HIDDEN}"""Final', 2, 'deepgym_solution is unavailable'),
        (', load_solution\n', ', lod_solution\n', 1, "cannot import name 'lod_solution'"),
    ],
    ids=['not there', 'misspelt'],
)
def test_a_missing_runtime_is_undecided_and_a_misspelt_name_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    old: str,
    new: str,
    code: int,
    said: str,
) -> None:
    """It is not there in Docker, on an image without sudo."""
    gym = scaffold('gym', 'multi-turn', tmp_path)
    source = (gym / 'verifier.py').read_text(encoding='utf-8')
    assert source.count(old) == 1
    (gym / 'verifier.py').write_text(source.replace(old, new), encoding='utf-8')

    assert _cli(command, str(gym)) == code
    assert f'Verifier error: ImportError: {said}' in capsys.readouterr().out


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
