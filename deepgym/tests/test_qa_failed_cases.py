"""``deepgym qa`` lists the cases that each answer failed, and why, in a file beside its report.
The agent of a build gets the same in its workspace. Agents broke a control of theirs on purpose, so
that QA would print why it fails."""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.builder_preview import preview_channel
from deepgym.factory.scaffold import scaffold
from deepgym.models import BatchResult, CaseResult, Environment, RunResult
from deepgym.qa import QACheck, QAOptions, QAReport, run_qa
from deepgym.qa.failed_cases import failed_cases, listed_as
from deepgym.qa.report import Outage
from deepgym.registry import load_environment_dir
from tests.test_factory import _cli
from tests.test_qa_mutants import needs_sandbox

_ONCE = QAOptions(reruns=0)


def _run(*failed: CaseResult, score: float = 0.0, error_type: str | None = None) -> RunResult:
    """A run that passed a case and failed those."""
    cases = [CaseResult(id='fine', passed=True), *failed]
    return RunResult(
        **{'score': score, 'passed': not failed, 'output': '', 'stderr': '', 'exit_code': 0},
        **{'execution_time_ms': 1, 'sandbox_id': '', 'cases': cases, 'error_type': error_type},
    )


def _report(**graded: RunResult) -> QAReport:
    check = QACheck(name='controls', status='pass', details='', graded=graded)
    return QAReport.from_run('gym', [check])


@needs_sandbox
def test_each_answer_is_listed_with_every_case_it_failed_and_why(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('cents', 'function', tmp_path)
    control = (gym / 'controls/must_fail/float_math.py').read_text().partition('\n')[2]
    result = local_dg.run(load_environment_dir(gym), control)
    wrong = [case for case in result.cases or [] if not case.passed]
    assert len(wrong) > 30  # Every one of them is there, however many.

    listed = failed_cases(run_qa(gym, local_dg, _ONCE))

    _, *answers = listed.strip().split('\n\n')
    assert [answer.partition('\n')[0] for answer in answers] == [
        'reference, must_pass/decimal_parse.py: score 1, 0 of 62 cases failed',
        f'must_fail/float_math.py: score 0, {len(wrong)} of 62 cases failed',
    ]
    assert answers[1].splitlines()[1:] == [
        f'- {case.id} ({case.input_summary}): {case.error}' for case in wrong
    ]


@needs_sandbox
@pytest.mark.parametrize(
    ('kind', 'source', 'target', 'status', 'answer'),
    [
        # A right answer that the verifier refuses, a wrong reference, and no shortcut at all.
        *(
            ('function', 'controls/must_fail/float_math.py', target, 'fail', answer)
            for target, answer in {
                'controls/must_pass/float_math.py': 'must_pass/float_math.py',
                'reference_solution.py': 'reference',
            }.items()
        ),
        (
            'repo-patch',
            'controls/must_zero/input_length.diff',
            'controls/must_fail/input_length.diff',
            'inconclusive',
            'must_fail/input_length.diff',
        ),
    ],
)
def test_a_check_that_did_not_pass_shows_its_answers_too(
    kind: str, source: str, target: str, status: str, answer: str, tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('cents', kind, tmp_path)
    (gym / target).parent.mkdir(exist_ok=True)
    (gym / source).replace(gym / target)

    report = run_qa(gym, local_dg, _ONCE)

    assert report.status == status
    assert f'\n{answer}: score 0, ' in failed_cases(report)


@needs_sandbox
def test_an_answer_that_failed_before_any_case_ran_is_listed_with_what_the_grader_said(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    """QA passes such a control, as it scores 0. It shows nothing of what its author meant."""
    gym = scaffold('cents', 'repo-patch', tmp_path)
    control = gym / 'controls/must_fail/never_applies.diff'
    control.parent.mkdir()
    shortcut = (gym / 'controls/must_zero/input_length.diff').read_text()
    control.write_text(shortcut.replace('def to_cents', 'def cents'))

    report = run_qa(gym, local_dg, _ONCE)

    assert report.passed
    assert (
        '\nmust_fail/never_applies.diff: score 0, no case reported: patch does not apply: '
        in failed_cases(report)
    )


@needs_sandbox
def test_the_first_run_of_an_answer_is_the_one_listed(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch, runs = local_dg.run_batch, Counter()

    def numbered(env: Environment, answers: Sequence[str], **options: object) -> BatchResult:
        graded = batch(env, answers, **options)
        for answer, run in zip(answers, graded.results, strict=True):
            runs[answer] += 1
            run.cases = [
                case.model_copy(update={'id': f'run {runs[answer]}'}) for case in run.cases or ()
            ]
        return graded

    monkeypatch.setattr(local_dg, 'run_batch', numbered)
    listed = failed_cases(run_qa(scaffold('cents', 'function', tmp_path), local_dg))
    assert 'must_fail/float_math.py: score 0, ' in listed
    assert '\n- run 1 (' in listed and '\n- run 2 (' not in listed


def test_answers_that_failed_alike_stand_together_and_a_case_without_an_error_shows_both() -> None:
    lost = CaseResult(id='a', passed=False, expected_summary="'x'", actual_summary="'y'")
    long = CaseResult(id='b', passed=False, error='Traceback:\n  line 1\nKeyError')
    listed = failed_cases(_report(one=_run(lost), two=_run(lost), three=_run(lost, long)))
    assert listed.partition('\n\n')[2] == (
        "one, two: score 0, 1 of 2 cases failed\n- a: expected 'x', got 'y'\n\n"
        "three: score 0, 2 of 3 cases failed\n- a: expected 'x', got 'y'\n"
        '- b: Traceback:\\n  line 1\\nKeyError\n'
    )


def test_a_run_without_a_verdict_shows_no_score() -> None:
    lost = CaseResult(id='a', passed=False, error='killed')
    listed = failed_cases(_report(one=_run(lost, error_type='sandbox_error')))
    assert 'one: no verdict, 1 of 2 cases failed\n- a: killed\n' in listed


def test_a_case_that_says_nothing_is_listed_all_the_same() -> None:
    listed = failed_cases(_report(one=_run(CaseResult(id='a', passed=False))))
    assert listed.endswith('1 of 2 cases failed\n- a: the grader gives no reason\n')


def test_no_text_is_cut_and_each_stands_in_one_line() -> None:
    long = CaseResult(id='a', passed=False, error='x' * 5000)
    assert f'- a: {"x" * 5000}\n' in failed_cases(_report(one=_run(long)))


@pytest.mark.parametrize(
    'said', [{'output': 'refused:\nno hunk'}, {'stderr': 'refused:\nno hunk\n'}]
)
def test_an_answer_without_a_case_makes_a_list_by_itself(said: dict[str, str]) -> None:
    nothing_ran = _run().model_copy(update={'cases': [], **said})
    listed = failed_cases(_report(one=nothing_ran))
    assert listed.endswith('one: score 0, no case reported: refused:\\nno hunk\n')


def test_a_failed_case_is_listed_whatever_the_score() -> None:
    paid = _run(CaseResult(id='a', passed=False, error='why'), score=1.0)
    assert 'one: score 1, 1 of 2 cases failed\n- a: why\n' in failed_cases(_report(one=paid))


def test_nothing_is_listed_if_no_answer_failed() -> None:
    assert failed_cases(_report(one=_run(score=1.0))) == ''
    assert failed_cases(QAReport.from_run('gym', [])) == ''


def test_no_credential_and_no_terminal_code_of_a_case_is_listed() -> None:
    key = 'sk-ant-api03-' + 'a1B2' * 20
    lost = CaseResult(id='a', passed=False, error=f'\x1b[2Jrefused: x-api-key: {key}')
    report = _report(**{'a\x1b[2J.diff': _run(lost)})
    listed = failed_cases(report.model_copy(update={'environment': 'gym\x1b[2J'}))
    assert key not in listed and '\x1b' not in listed and 'refused: ' in listed


def test_neither_a_report_nor_its_json_holds_the_runs() -> None:
    """They go into approvals, build records and the lists of the DeepGym UI."""
    report = _report(one=_run(CaseResult(id='a', passed=False, error='why')))
    assert report.checks[0].graded['one'].cases
    for shown in (report.model_dump_json(), repr(report)):
        assert 'why' not in shown and 'graded' not in shown
    assert QAReport.model_validate(report.model_dump(round_trip=True)).checks[0].graded == {}


@needs_sandbox
def test_the_agent_of_a_build_gets_what_a_persons_own_qa_writes_and_no_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    gym = scaffold('cents', 'repo-patch', tmp_path / 'envs')
    source_note = tmp_path / 'SOURCE.md'
    source_note.write_text('A fix and its parent revision.')

    def listed(folder: Path) -> str:
        monkeypatch.setenv('DEEPGYM_QA_DIR', str(folder))
        assert _cli('qa', str(gym), '--mode', 'local') == 0
        (report,) = folder.glob('cents-*.json')
        path = report.with_suffix('.cases.txt')
        said = capsys.readouterr().out
        assert f'Cases that each answer failed, and why: {path}\n' in said
        return path.read_text(encoding='utf-8')

    with preview_channel(tmp_path, 'local', unsafe_local_qa=True) as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        agents = listed(tmp_path / 'qa')
        assert _cli('qa', str(gym), '--mode', 'local', '--json') == 0
        assert json.loads(capsys.readouterr().out)[0]['status'] == 'pass'  # And nothing else.
    monkeypatch.delenv('DEEPGYM_BUILD_CHANNEL')
    assert gate_build(gym, 'local', source_note).passed  # It leaves its own controls in the gym.

    assert 'must_zero/input_length.diff: score 0, ' in agents
    assert '\na diff that changes no bytes, ' in agents
    assert "\n- case_1 ('0.29'): expected 29, got " in agents
    assert agents == listed(tmp_path / 'by_a_person')


@needs_sandbox
def test_json_stays_json_and_the_list_of_an_earlier_run_goes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    gym = scaffold('cents', 'function', tmp_path)
    assert _cli('qa', str(gym), '--reruns', '1', '--json') == 0
    (report,) = json.loads(capsys.readouterr().out)
    assert report['status'] == 'pass'
    assert len(list((tmp_path / 'qa').glob('cents-*.cases.txt'))) == 1

    (gym / 'verifier.py').unlink()  # So nothing is graded, and the list is of a report no more.
    assert _cli('qa', str(gym)) == 1
    assert 'Cases that' not in capsys.readouterr().out
    assert not list((tmp_path / 'qa').glob('cents-*.cases.txt'))


def test_a_list_without_a_case_is_not_called_one_of_cases() -> None:
    """As of a Harbor task whose tests leave no report."""
    scored = _run().model_copy(update={'cases': None, 'output': 'reward.txt: 0'})
    alone, beside = _report(one=scored), _report(one=scored, two=_run())

    assert failed_cases(alone).startswith('What the verifier said of each answer, in QA of gym.\n')
    assert listed_as(alone) == 'What the verifier said of each answer'
    assert listed_as(beside) == 'Cases that each answer failed, and why'


def test_a_set_names_the_list_of_a_broken_gym_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Here behind one that could not run, which has no list, and one that passes with a list."""
    results = {'no_sandbox': 'inconclusive', 'good': 'pass', 'broken': 'fail'}
    now = datetime.now(timezone.utc)

    def report(name: str, *_: object) -> QAReport:
        check = QACheck(name='controls', status=results[name], details='', graded={'a': _run()})
        outage = Outage(at=now, why='no answer') if name == 'no_sandbox' else None
        return QAReport(environment=name, checks=[check], created_at=now, outage=outage)

    entries = [{'path': f'environments/{name}'} for name in results]
    monkeypatch.setattr('deepgym.registry.list_environments', lambda: entries)
    monkeypatch.setattr('deepgym.qa.run_qa', report)
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path))

    assert _cli('qa', '--all') == 1

    said = 'Cases that each answer failed, and why: beside the reports, such as broken.cases.txt'
    assert f'{said} (2 of 3 have one)\n' in capsys.readouterr().out
