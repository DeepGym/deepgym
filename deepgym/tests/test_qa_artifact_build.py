"""`deepgym build` grades the wrong versions of a data answer, and its exit code says how."""

import json
import os
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.builder_gate import ARTIFACT_COVERAGE, gate_build
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.qa.checks import episode
from deepgym.registry import load_environment_dir
from tests.test_qa_artifact_answers import _answer_gym, _grades
from tests.test_qa_artifact_checks import (
    _DONE,
    _RST_NOTES,
    _SOUND,
    _SOURCE,
    _TOTALS,
    _WEAK,
    _ledger,
    _write,
)
from tests.test_qa_mutants import needs_sandbox


def _echo(report: str) -> list[dict[str, str]]:
    """Actions that deliver *report* with a command."""
    return [{'action_type': 'bash', 'content': f"echo '{report}' > report.json"}, _DONE]


@pytest.mark.parametrize(
    ('check', 'reference', 'status', 'mutants'),
    [
        (_SOUND, _write(_TOTALS), 'pass', '5/5 data mutants killed in local mode'),
        (
            _WEAK,
            _write(_TOTALS),
            'fail',
            '4/5 data mutants killed in local mode; verifier too weak, survived: '
            'report.json, swap A and B',
        ),
        # QA can make no wrong version of what a command writes.
        (_SOUND, _echo(_TOTALS), 'inconclusive', 'QA can make no wrong version of what a bash'),
        # Nor of a file it does not know as data, so that file stays uncovered.
        (
            _SOUND,
            [_RST_NOTES, *_write(_TOTALS)],
            'inconclusive',
            '5/5 data mutants killed in local mode; inconclusive: '
            'notes.rst holds no value QA can change',
        ),
    ],
)
def test_the_build_gate_grades_each_wrong_version_of_a_report(
    tmp_path: Path, check: str, reference: list[dict[str, str]], status: str, mutants: str
) -> None:
    report = gate_build(_ledger(tmp_path, check, reference), 'local', tmp_path / 'SOURCE.md')

    checks = {found.name: found for found in report.checks}
    assert report.status == status, report
    assert checks['mutants_killed'].details.startswith(mutants)
    # An output whose wrong versions were not all graded is reported as uncovered.
    assert (ARTIFACT_COVERAGE in checks) == (status == 'inconclusive')


@pytest.mark.parametrize(
    ('answer', 'check', 'status', 'mutants'),
    [
        pytest.param(
            _TOTALS,
            _SOUND,
            'pass',
            'mutation score 5/5 (100%) of 5 mutants in local mode',
            marks=needs_sandbox,
        ),
        pytest.param(
            _TOTALS,
            _WEAK,
            'fail',
            'mutation score 4/5 (80%) of 5 mutants in local mode; survived: swap A and B',
            marks=needs_sandbox,
        ),
        # An answer QA cannot change stays unproven, as every answer that is not code does.
        (
            '{"answer": null}',
            "report == {'answer': None}",
            'inconclusive',
            'reference is not Python code or has nothing to mutate',
        ),
    ],
)
def test_the_build_gate_grades_each_wrong_version_of_a_json_answer(
    tmp_path: Path, answer: str, check: str, status: str, mutants: str
) -> None:
    gym = tmp_path / 'envs' / 'ledger_answer'
    _answer_gym(gym, answer, _grades(check))
    (tmp_path / 'SOURCE.md').write_text(_SOURCE)

    report = gate_build(gym, 'local', tmp_path / 'SOURCE.md')

    checks = {found.name: found for found in report.checks}
    assert report.status == status, report
    assert checks['mutants_killed'].details.startswith(mutants)
    # Only an episode lists its uncovered output, so this build exits 2 and never 3.
    assert ARTIFACT_COVERAGE not in checks


@pytest.mark.usefixtures('bare_host')  # The build reads the host's login: the test's own.
@pytest.mark.parametrize(
    ('check', 'reference', 'code', 'status', 'where', 'details'),
    [
        # A verifier that refuses every wrong version of the report passes the build.
        (
            _SOUND,
            _write(_TOTALS),
            0,
            'pass',
            'mutants_killed',
            '5/5 data mutants killed in local mode',
        ),
        # This one pays the report with the accounts swapped.
        (_WEAK, _write(_TOTALS), 1, 'fail', 'mutants_killed', 'survived: report.json, swap A'),
        # QA can make no wrong version of what a command writes, so a reviewer has to.
        (_WEAK, _echo(_TOTALS), 3, 'inconclusive', ARTIFACT_COVERAGE, 'covered all of report.json'),
    ],
)
def test_build_checks_a_ledger_report_for_wrong_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    local_dg: DeepGym,
    check: str,
    reference: list[dict[str, str]],
    code: int,
    status: str,
    where: str,
    details: str,
) -> None:
    source = _ledger(tmp_path, check, reference)
    author = tmp_path / 'claude'
    author.write_text(
        f'#!{sys.executable}\nimport shutil\nfrom pathlib import Path\n'
        f'shutil.copytree({str(source)!r}, "envs/ledger")\n'
        f'Path("SOURCE.md").write_text({_SOURCE!r})\n'
    )
    author.chmod(0o755)
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path), os.environ['PATH']]))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    command = ['deepgym', 'build', str(source), '--agent', 'claude', '--mode', 'local']
    command += ['--unsafe-local-qa', '--out', str(tmp_path / 'workspace')]
    monkeypatch.setattr(sys, 'argv', command)

    if code:
        with pytest.raises(SystemExit) as exited:
            main()
        assert exited.value.code == code
    else:
        main()

    out, _ = capfd.readouterr()
    advice = 'review verifier.py and add discriminating must_zero controls before approving'
    assert (advice in out) == (code == 3)
    (saved,) = (tmp_path / 'qa').glob('ledger-*.json')
    report = json.loads(saved.read_text())
    assert report['status'] == status and report['passed'] == (code == 0)
    checks = {found['name']: found for found in report['checks']}
    passing = ('reference_passes', 'deterministic', 'empty_fails', 'busy_fails', 'random_fails')
    assert all(checks[name]['passed'] for name in (*passing, 'controls'))
    assert details in checks[where]['details']
    # The gym was delivered. Only the weak verifier pays the report with the accounts swapped.
    (delivered,) = tmp_path.glob('workspace-gym-*/envs/ledger')
    # Saved by the folder the gate tested, as `deepgym qa FOLDER` saves a folder's report.
    assert report['folder'] == str(delivered.resolve())
    env = load_environment_dir(delivered)
    assert isinstance(env, MultiTurnEnvironment)
    swapped = [Action.model_validate(action) for action in _write('{"A": 11, "B": 7}')]
    wrong = episode(env, swapped, local_dg)
    assert wrong.has_verdict and wrong.passed == (check == _WEAK)
