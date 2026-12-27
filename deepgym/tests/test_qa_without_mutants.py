"""The mutation check runs only with ``--mutants``. A report, an approval and ``deepgym check`` name
it among the checks that did not run when nobody asked for it."""

import json
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE, approval_check, approve, content_hashes
from deepgym.factory.scaffold import scaffold
from deepgym.harbor.export_set import export_set
from deepgym.qa import QACheck, QAOptions, QAReport, format_table, run_qa
from deepgym.qa.report import QA_RULES_VERSION, QAStatus
from tests.test_qa_artifact_answers import _answer_gym, _grades
from tests.test_qa_artifact_checks import _SOUND, _TOTALS
from tests.test_qa_mutants import needs_sandbox

NOT_ASKED_FOR = (
    'Not asked for: mutants_killed. With --mutants, QA breaks the reference in small ways, where '
    'it can, and each broken version must fail.'
)


def _report(**checks: QAStatus) -> QAReport:
    named = [QACheck(name=name, status=status, details='') for name, status in checks.items()]
    return QAReport.from_run('env', named)


def _approve(gym: Path, monkeypatch: pytest.MonkeyPatch, *flags: str) -> None:
    """``deepgym qa GYM --approve`` with *flags*, which passes."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(gym.parent / 'reports'))
    argv = ['deepgym', 'qa', str(gym), '--reruns', '1', *flags, '--approve', '--by', 'Jane Doe']
    monkeypatch.setattr(sys, 'argv', argv)
    main()


def test_an_approval_without_the_mutation_check_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('env', 'function', tmp_path)

    _approve(gym, monkeypatch)

    printed = capsys.readouterr()
    result, unasked, *_paths = printed.out.splitlines()[-4:]
    assert result == 'Environments: 1 passed, 0 failed, 0 inconclusive, 0 skipped'
    assert unasked == NOT_ASKED_FOR
    assert printed.err.splitlines() == [
        f'Approved: {gym / APPROVAL_FILE}',
        'Checks that did not run: mutants_killed',
    ]
    approval = json.loads((gym / APPROVAL_FILE).read_text(encoding='utf-8'))
    assert approval['report']['not_run'] == ['mutants_killed']
    assert approval_check(gym).details.endswith('; checks that did not run: mutants_killed')


def test_an_approval_names_every_check_that_did_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('env', 'repo-patch', tmp_path)

    _approve(gym, monkeypatch)

    unrun = 'Checks that did not run: stub_fails, hack_resistant, mutants_killed'
    assert capsys.readouterr().err.splitlines()[-1] == unrun


@needs_sandbox
def test_with_the_mutation_check_and_json_it_names_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = tmp_path / 'totals'
    _answer_gym(gym, _TOTALS, _grades(_SOUND))  # data, so it has no function to make a stub of

    _approve(gym, monkeypatch, '--mutants', '--json')

    printed = capsys.readouterr()
    (report,) = json.loads(printed.out)
    assert (report['status'], report['not_run']) == ('pass', ['stub_fails', 'reference_hidden'])
    assert printed.err.splitlines()[-2:] == [
        f'Approved: {gym / APPROVAL_FILE}',
        'Checks that did not run: stub_fails, reference_hidden',
    ]


@needs_sandbox
def test_an_approval_with_the_mutation_check_leaves_nothing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym = scaffold('env', 'function', tmp_path)

    _approve(gym, monkeypatch, '--mutants')

    printed = capsys.readouterr()
    assert 'mutants_killed: mutation score' in printed.out
    assert 'Not asked for' not in printed.out
    assert printed.err.splitlines() == [f'Approved: {gym / APPROVAL_FILE}']
    assert approval_check(gym).status == 'pass'
    assert 'did not run' not in approval_check(gym).details


def test_an_earlier_approval_stays_valid_and_names_the_check_too(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('env', 'function', tmp_path)
    report = run_qa(gym, local_dg, QAOptions(reruns=1))
    path = approve(gym, report, 'Jane Doe', content_hashes(gym), [])
    earlier = json.loads(path.read_text(encoding='utf-8'))
    earlier['report']['not_run'] = []  # as DeepGym 0.8.18 and earlier wrote it
    path.chmod(0o644)
    path.write_text(json.dumps(earlier), encoding='utf-8')

    check = approval_check(gym)

    assert (QA_RULES_VERSION, check.status) == (9, 'pass')
    assert check.details.endswith('; checks that did not run: mutants_killed')


@pytest.mark.parametrize(
    ('report', 'not_run'),
    [
        (_report(reference_passes='pass'), ['mutants_killed']),
        (_report(reference_passes='fail'), ['mutants_killed']),
        (_report(reference_passes='inconclusive'), ['mutants_killed']),
        (_report(reference_passes='pass', mutants_killed='pass'), []),
        (_report(reference_passes='pass', mutants_killed='skip'), ['mutants_killed']),
        # No reference was judged, so there was nothing to break.
        (_report(load='fail'), []),
        (_report(skipped='skip'), ['skipped']),
        (_report(hack_resistant='pass'), []),
    ],
)
def test_a_report_on_a_reference_names_the_check_once(report: QAReport, not_run: list[str]) -> None:
    assert report.not_run == not_run


def test_only_a_pass_says_what_was_not_asked_for() -> None:
    passed, failed = _report(reference_passes='pass'), _report(reference_passes='fail')
    complete = _report(reference_passes='pass', mutants_killed='pass')

    assert format_table([complete, passed, passed]).count(NOT_ASKED_FOR) == 1
    assert NOT_ASKED_FOR not in format_table([complete, failed])


def test_check_suggests_the_approval_and_when_to_add_the_mutation_check(tmp_path: Path) -> None:
    gym = scaffold('env', 'function', tmp_path)

    assert approval_check(gym).details == (
        f'not approved yet: deepgym qa {gym} --approve --by NAME once it passes; for a reference '
        'in Python or JSON add --mutants, which also tries broken versions of it'
    )


def test_a_reference_too_deep_to_mutate_is_approved_checked_and_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('env', 'function', tmp_path)
    branches = ''.join(f'    elif n == {n}:\n        return {n}\n' for n in range(400))
    chain = f'\n\ndef unused(n):\n    if n < 0:\n        return n\n{branches}'
    reference = gym / 'reference_solution.py'
    reference.write_text(reference.read_text(encoding='utf-8') + chain, encoding='utf-8')
    assert approval_check(gym).status == 'skip'

    _approve(gym, monkeypatch)

    assert approval_check(gym).status == 'pass'
    (task,), left_out = export_set([gym], tmp_path / 'tasks')
    assert (task.qa.approval, task.qa.checks['mutants_killed'], left_out) == ('pass', 'skip', {})
