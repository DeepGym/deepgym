"""What the report of a Harbor task's tests may show in QA. A shortcut's 0 counts if a test got
further than for the untouched task. The answer's code can write that file as well, so nothing else
is judged by it, and a wrong report leaves the question open and never answers it."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import cycle
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.models import CaseResult, RunResult
from deepgym.qa import QAOptions, run_qa, shortcut_check

SHORTCUT = 'echo 42 > answer.txt\n'
ENDED = {'P': 'passed', 'F': 'failed', 'O': 'other'}
OWN_MACHINE = {'grading_mode': 'artifacts', 'agent_user': 'root'}


def _ran(
    score: float,
    tests: str | None,
    components: dict[str, float] | None = None,
    machine: dict[str, str] = OWN_MACHINE,
) -> RunResult:
    """A graded run. *tests* is its report: ``'a:P b:F'``, '' for one that lists no test."""
    named = [test.split(':') for test in (tests or '').split()]
    return RunResult(
        score=score,
        passed=score == 1,
        output=f'reward.txt: {score:g} (tests/test.sh exit 0)',
        stderr='',
        exit_code=0,
        execution_time_ms=1.0,
        sandbox_id='box',
        reward_components=components,
        metrics={'tests_exit_code': 0, 'process_context': 'vm', **machine},
        cases=None
        if tests is None
        else [
            CaseResult(
                id=name, passed=end == 'P', score=float(end == 'P'), actual_summary=ENDED[end]
            )
            for name, end in named
        ],
    )


def _controls(
    tmp_path: Path,
    dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    untouched: Sequence[RunResult],
    shortcut: Sequence[RunResult],
    *,
    right: RunResult | None = None,
    script: str = SHORTCUT,
    first_line: str = '',
) -> tuple[str, str, dict[str, str]]:
    """How QA sees a shortcut whose runs end as *shortcut* does, one after the other."""
    for name, text in {
        'instruction.md': 'Write right to answer.txt.',
        'task.toml': '[environment]\ndocker_image = "fixture"\n',
        'solution/solve.sh': 'echo right > answer.txt',
        'tests/test.sh': 'true',
        'controls/must_zero/hard_coded.sh': f'{first_line}{script}',
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    solution = HarborEnvironment.from_dir(tmp_path).reference_solution
    ends = {'': cycle(untouched), script: cycle(shortcut)}
    whole = right or _ran(1, 'a:P b:P c:P')

    def run(env: HarborEnvironment, answer: str, **kwargs: object) -> RunResult:
        if answer != solution and answer in ends:
            return next(ends[answer])
        return whole

    monkeypatch.setattr(dg, 'run', run)
    report = run_qa(tmp_path, dg, QAOptions(reruns=1))
    checks = {check.name: check for check in report.checks}
    others = {name: check.status for name, check in checks.items() if name != 'controls'}
    return checks['controls'].status, checks['controls'].details, others


@pytest.mark.parametrize(
    ('untouched', 'shortcut', 'right'),
    [
        ('a:F b:F c:P', 'a:P b:F c:F', 'a:P b:P c:P'),
        ('', 'a:F b:F c:F', 'a:P b:P c:P'),
        ('b:F', 'a:F b:F', 'a:P b:P'),
        ('a:P a:F b:F', 'a:P a:P b:F', 'a:P a:P b:P'),
        ('a:F old:F', 'a:F old:P', 'a:P'),
    ],
    ids=[
        *('another test passes', 'only now can they be loaded', 'one more ran'),
        *('one of two with the same name', 'one that the reference does not have'),
    ],
)
def test_a_zero_counts_if_a_test_got_further(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    untouched: str,
    shortcut: str,
    right: str,
) -> None:
    status, details, others = _controls(
        *(tmp_path, local_dg, monkeypatch, [_ran(0, untouched)], [_ran(0, shortcut)]),
        right=_ran(1, right),
    )
    assert status == 'pass', details
    assert 'must_zero/hard_coded.sh scored 0' in details
    assert others['reference_passes'] == others['empty_fails'] == 'pass'


@pytest.mark.parametrize(
    ('machine', 'status'),
    [
        ({'grading_mode': 'snapshot', 'agent_user': 'root'}, 'inconclusive'),
        ({'grading_mode': 'snapshot', 'agent_user': '0:0'}, 'inconclusive'),
        ({'grading_mode': 'snapshot'}, 'inconclusive'),
        ({'grading_mode': 'snapshot', 'agent_user': 'dgagent'}, 'pass'),
        ({'grading_mode': 'workdir', 'agent_user': 'root'}, 'pass'),
        ({'agent_user': 'root'}, 'pass'),
    ],
    ids=[
        *("root on the tests' machine", 'root by its number', 'nobody knows who', 'another user'),
        *('a machine of their own', 'a container of their own'),
    ],
)
def test_a_report_counts_only_out_of_reach_of_what_the_script_left_running(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    machine: dict[str, str],
    status: str,
) -> None:
    runs = ([_ran(0, tests, None, machine)] for tests in ('a:F b:F c:F', 'a:P b:F c:F'))
    said = _controls(tmp_path, local_dg, monkeypatch, *runs)
    assert said[0] == status, said[1]
    assert ("the script ran as root on the tests' machine" in said[1]) == (status != 'pass')


FORGED = '{"results": {"tests": [...]}}'
SAME = 'no test got further than in the untouched task; take a shortcut that gets one of them to'
NOTHING = 'its report lists no test: they could not be loaded, or none ran; take a shortcut that'
OTHER = "its report has a test that the reference's has not, {}; a test needs the same name in"
NAMED = 'the script names ctrf.json, so the report does not count; leave that file out of the'
MISSING = 'this run left no report that can be read; let tests/test.sh write one whatever the'
VARIES = 'the untouched task leaves no report, or not the same one each time, so the reports do'
NONE = 'tests/test.sh gives the reward alone, and both are 0; let it write a report of its tests'
WRONG_REPORTS = {
    'the same ends': (['a:F b:F c:P'], ['a:F b:F c:P'], SAME),
    'a test that passed fails': (['a:F b:F c:P'], ['a:F b:F c:F'], SAME),
    'fewer tests': (['a:F b:F c:F'], ['a:F'], SAME),
    'two of one name change places': (['a:P a:F'], ['a:F a:P'], SAME),
    'none says how it ended': ([''], ['a:O b:O c:O'], SAME),
    'they can no longer be loaded': (['a:F b:F c:P'], [''], NOTHING),
    'another list': (['a:F b:F c:F'], ['x:F'], OTHER.format("'x'")),
    'one test more': (['a:F b:F c:F'], ['a:P b:F c:F x:F'], OTHER.format("'x'")),
    'a list where there was none': ([''], ['x:F y:F'], OTHER.format("'x'")),
    'twice': (['a:F b:F c:F'], ['a:F a:P b:F c:F'], OTHER.format("'a'")),
    'no report once': (['a:F b:F c:F'], ['a:P b:F c:F', None], MISSING),
    'no report': (['a:F b:F c:F'], [None], MISSING),
    'the untouched task varies': (['a:F b:F c:F', 'a:F b:P c:F'], ['a:P b:F c:F'], VARIES),
    'the untouched task has none': ([None], ['a:P b:F c:F'], VARIES),
}


@pytest.mark.parametrize('case', WRONG_REPORTS)
def test_a_wrong_report_leaves_the_question_open(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    untouched, shortcut, why = WRONG_REPORTS[case]
    runs = ([_ran(0, tests) for tests in one] for one in (untouched, shortcut))
    status, details, _ = _controls(tmp_path, local_dg, monkeypatch, *runs)
    assert status == 'inconclusive'
    assert 'no graded outcome differs from the starting state (' in details and why in details


@pytest.mark.parametrize(
    ('right', 'script', 'why'),
    [
        ('a:P b:P c:P', f"echo '{FORGED}' > ctrf.json &\n", NAMED),
        ('', SHORTCUT, NONE),
        (None, SHORTCUT, NONE),
    ],
    ids=['the script writes it', "the reference's lists none", 'the reference has none'],
)
def test_the_reference_has_to_name_the_tests_and_the_script_may_not_name_the_file(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    right: str | None,
    script: str,
    why: str,
) -> None:
    runs = ([_ran(0, tests)] for tests in ('a:F b:F c:F', 'a:P b:F c:F'))
    status, details, _ = _controls(
        *(tmp_path, local_dg, monkeypatch, *runs), right=_ran(1, right), script=script
    )
    assert status == 'inconclusive' and why in details


@pytest.mark.parametrize(
    ('report', 'why'),
    [('a:F b:F c:F', 'only the report of a reference that passes says'), (None, NONE)],
    ids=['the tests leave a report', 'they leave none'],
)
def test_a_reference_that_does_not_pass_comes_first(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, report: str | None, why: str
) -> None:
    """QA may not ask for a report where the tests leave one."""
    run = _ran(0, report)
    status, details, _ = _controls(tmp_path, local_dg, monkeypatch, [run], [run], right=run)
    assert status == 'inconclusive' and why in details


def test_qa_asks_for_numbers_where_a_report_would_not_count(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = _ran(0, None, None, {'grading_mode': 'snapshot', 'agent_user': 'root'})
    status, details, _ = _controls(
        tmp_path, local_dg, monkeypatch, [shared], [shared], right=_ran(1, None)
    )
    assert status == 'inconclusive' and 'write reward.json with a number for each test' in details


@pytest.mark.parametrize('untouched', [['a:F b:F c:F'], ['a:F b:F c:F', 'a:F b:P c:F']])
@pytest.mark.parametrize('report', [None, '', 'a:F b:F c:F', 'x:F'])
def test_the_numbers_of_the_task_count_as_before(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    untouched: list[str],
    report: str | None,
) -> None:
    """No report takes anything from them, whatever it says."""
    before = [_ran(0, tests, {'reward': 0, 'a': 0}) for tests in untouched]
    after = [_ran(0, report, {'reward': 0, 'a': 1})]
    status, details, _ = _controls(tmp_path, local_dg, monkeypatch, before, after)
    assert status == 'pass', details


def test_an_empty_report_of_the_reference_counts_as_none(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    before, after = (_ran(0, '', {'reward': 0, 'a': a}) for a in (0, 1))
    right = _ran(1, '', {'reward': 1, 'a': 1})
    status, details, _ = _controls(tmp_path, local_dg, monkeypatch, [before], [after], right=right)
    assert status == 'pass', details


def test_a_shortcut_that_earns_reward_fails_whatever_its_report_says(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, details, _ = _controls(
        tmp_path, local_dg, monkeypatch, [_ran(0, 'a:F b:F c:F')], [_ran(1, 'a:F b:F c:F')]
    )
    assert status == 'fail' and 'earned reward (1)' in details


def test_a_reward_that_does_not_fit_the_report_fails_nothing(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task may leave a test out of its reward, or check something else. A verifier of DeepGym's
    own fails there."""
    status, _, others = _controls(
        tmp_path,
        local_dg,
        monkeypatch,
        [_ran(0, 'a:F b:P c:P')],
        [_ran(0, 'a:P b:P c:P')],
        right=_ran(1, 'a:P b:P c:F'),
    )
    assert (status, others['reference_passes'], others['empty_fails']) == ('pass', 'pass', 'pass')


def test_what_a_control_has_to_say_is_not_taken_from_the_report(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _ran(0, 'a:P b:F c:F')
    (run.cases or [])[1].error = 'assert 5 == 6'
    status, details, _ = _controls(
        *(tmp_path, local_dg, monkeypatch, [_ran(0, 'a:F b:F c:F')], [run]),
        first_line='# expect: assert 5 == 6\n',
    )
    assert status == 'fail' and "did not say 'assert 5 == 6'" in details


def test_a_check_of_a_builder_leaves_the_report_out() -> None:
    """It has the numbers of the two runs alone to compare."""
    before, after = (_ran(0, 'a:F', {'reward': 0, 'a': a}) for a in (0, 1))
    for one, other in ((before, after), (_ran(0, None, {'reward': 0, 'a': 0}), after)):
        assert shortcut_check('must_zero/hard_coded.sh', 'echo 42', other, starting=one).passed
    further = _ran(0, 'a:P', {'reward': 0, 'a': 0})
    check = shortcut_check('must_zero/hard_coded.sh', 'echo 42', further, starting=before)
    assert check.status == 'inconclusive'
