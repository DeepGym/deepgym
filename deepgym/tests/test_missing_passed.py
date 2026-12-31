"""A verifier that returns a score and does not say whether the answer passed. One rule decides it,
``deepgym check`` names the verifier, and no recorded verdict changes."""

import json
import shutil
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.compare import attempts_from_traces, compare
from deepgym.exceptions import VerifierError
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment, RunResult
from deepgym.qa.protocol import protocol_check
from deepgym.qa.report import QACheck, QAReport, format_table
from deepgym.qa.trace_checks import suspicious_success
from deepgym.sandbox import parse_verifier_output
from deepgym.traces import Trace
from tests.test_compare import _result, _trace
from tests.test_factory import _cli
from tests.test_qa_mutants import needs_sandbox

_PRINTS = "\n\nif __name__ == '__main__':\n    print(json.dumps(verify(sys.argv[1])))\n"
_NUMBER = """
from deepgym_solution import load_solution


def verify(solution_path, test_cases_path=None):
    solution = load_solution(solution_path)
    return float(hasattr(solution, 'to_cents') and solution.to_cents('0.29') == 29)
"""


def _run(returned: str) -> RunResult:
    env = Environment(task='t', verifier_code=f'return {returned}\n')
    return DeepGym(mode='local').run(env, 'an answer')


@pytest.mark.parametrize(
    ('score', 'solved'), [(1.0, True), (0.9999999, True), (0.99, False), (0.5, False), (0.0, False)]
)
def test_a_dict_without_it_passes_with_full_marks_only(score: float, solved: bool) -> None:
    """A verifier can say `passed` for a right answer and leave it out where it gives a part."""
    result = _run(f'{{"score": {score}}}')
    assert (result.score, result.passed, result.exit_code) == (score, solved, int(not solved))
    assert result.metrics == {'passed_from': 'score'}


@pytest.mark.parametrize(('score', 'solved'), [(1.0, True), (0.5, True), (0.49, False)])
def test_a_number_passes_from_the_half_on_as_ever(score: float, solved: bool) -> None:
    result = _run(f'{score}')
    assert (result.score, result.passed, result.metrics) == (score, solved, None)


def test_what_a_dict_says_counts_whatever_the_score() -> None:
    failed, passed = (
        _run(f'{{"score": {s}, "passed": {p}}}') for s, p in ((1.0, False), (0.1, True))
    )
    assert (failed.score, failed.passed, failed.metrics) == (1.0, False, None)
    assert (passed.score, passed.passed, passed.metrics) == (0.1, True, None)


def test_its_own_metrics_stay_and_a_batch_counts_the_passes() -> None:
    returned = '{"score": 1.0, "metrics": {"lines": 3}}'
    env = Environment(task='t', verifier_code=f'return {returned}\n')
    batch = DeepGym(mode='local').run_batch(env, ['one', 'two'])
    assert (batch.passed, batch.avg_score) == (2, 1.0)
    assert batch.results[0].metrics == {'lines': 3, 'passed_from': 'score'}


@pytest.mark.parametrize(
    ('printed', 'said'),
    [
        ({'score': 1.0, 'details': 'fine'}, 'no "passed", only score, details; print "score" and'),
        ({'passed': True}, 'no "score", only passed; print "score" and'),
        ({}, 'no "score" and no "passed", it is empty; print "score" and'),
    ],
)
def test_a_script_has_to_print_both(printed: dict[str, object], said: str) -> None:
    with pytest.raises(VerifierError) as refused:
        parse_verifier_output(json.dumps(printed))
    assert said in str(refused.value) and 'true only if the answer solves' in str(refused.value)


def _protocol(gym: Path) -> QACheck:
    checks = check_env(gym, DeepGym(mode='local'))
    return next(check for check in checks if check.name == 'protocol')


@needs_sandbox
def test_check_names_a_verifier_that_leaves_it_out(tmp_path: Path) -> None:
    gym = scaffold('cents', 'function', tmp_path)
    verifier = gym / 'verifier.py'
    whole = verifier.read_text(encoding='utf-8')
    without = whole.replace("        'passed': solved,\n", '')
    assert without != whole and _protocol(gym).passed

    verifier.write_text(without, encoding='utf-8')
    returned = _protocol(gym)
    assert returned.status == 'fail' and returned.details == (
        "the verifier returns no 'passed', so only an answer with full marks counts as solved; "
        "say it in the dict, as in {'score': score, 'passed': score > 0.999999}"
    )
    example = returned.details.partition(' as in ')[2]
    weights = 0.7 + 0.2 + 0.1  # 0.9999999999999999
    said = [eval(example, {'score': score})['passed'] for score in (weights, 1.0, 0.99, 0.0)]
    assert said == [True, True, False, False]
    verifier.write_text(f'import json\nimport sys\n{without}{_PRINTS}', encoding='utf-8')
    printed = _protocol(gym)
    assert printed.status == 'fail' and 'JSON has no "passed", only score' in printed.details
    assert 'ran:' not in printed.details


@pytest.mark.parametrize(
    ('right', 'wrong', 'remark'),
    [
        (True, False, ''),
        (1, 0, "1 for 'passed', which counts as true"),
        ('yes', 'no', "'yes' for 'passed', which counts as true"),
        (True, 0.0, "0.0 for 'passed', which counts as false"),
    ],
)
def test_check_remarks_on_what_a_script_prints_in_place_of_true_or_false(
    right: object, wrong: object, remark: str
) -> None:
    """It counts as ever, so the gym still passes. QA's table says it too."""
    code = f"""import json, sys
if __name__ == '__main__':
    ok = open(sys.argv[1]).read() == 'right'
    verdict = {{'score': float(ok), 'passed': {right!r} if ok else {wrong!r}}}
    print(json.dumps(verdict | {{'cases': [{{'id': 'a', 'passed': ok, 'error': 'no'}}]}}))
"""
    env = Environment(task='t', verifier_code=code)
    results = [DeepGym(mode='local').run(env, answer) for answer in ('right', 'wrong')]
    assert [(result.score, result.passed) for result in results] == [(1.0, True), (0.0, False)]

    check = protocol_check(results)
    said = f". But the verifier prints {remark}: print true or false itself, as in {{'score': "
    assert check.passed and check.details.startswith('1 cases per run; every failed case says why')
    assert (said in check.details) is bool(remark)
    table = format_table([QAReport.from_run('gym', [check])])
    assert (f'gym: protocol: {check.details}\n' in table) is bool(remark)


@needs_sandbox
def test_qa_approves_no_gym_that_check_refuses_for_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    gym = scaffold('cents', 'function', tmp_path)
    shutil.rmtree(gym / 'controls')
    (gym / 'verifier.py').write_text(_NUMBER, encoding='utf-8')

    assert _cli('qa', str(gym), '--reruns', '1', '--approve', '--by', 'Jane', '--json') == 1

    (report,) = json.loads(capsys.readouterr().out)
    refused = {check['name']: check['details'] for check in report['checks'] if not check['passed']}
    assert refused == {'protocol': _protocol(gym).details}
    assert not (gym / 'approval.json').exists()


def test_no_reference_is_said_to_report_nothing_where_there_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    gym = scaffold('cents', 'function', tmp_path)
    (gym / 'verifier.py').write_text(_NUMBER, encoding='utf-8')
    (gym / 'reference_solution.py').unlink()

    assert _cli('qa', str(gym), '--json') == 1

    (report,) = json.loads(capsys.readouterr().out)
    said = {check['name']: check['details'] for check in report['checks']}
    assert said['reference_passes'] == 'no reference_solution.py found' and 'protocol' not in said


def test_one_that_leaves_out_both_is_told_of_both_at_once() -> None:
    env = Environment(task='t', verifier_code='return {"score": 1.0}\n')
    details = protocol_check([DeepGym(mode='local').run(env, 'x')]).details
    first, _, second = details.partition('. Also, ')
    assert first.startswith("the reference run reports no per-case results; return a 'cases' list")
    assert second.startswith("the verifier returns no 'passed', so only") and "'passed': " in second


def test_a_patch_whose_tests_ran_its_code_needs_no_cases() -> None:
    env = Environment(task='t', verifier_code='return {"score": 1.0, "passed": True}\n')
    run = DeepGym(mode='local').run(env, 'x')
    assert protocol_check([run]).status == 'fail'
    assert protocol_check([run], witnessed_reference=True).passed


@needs_sandbox
@pytest.mark.parametrize(
    ('says', 'scored'), [('False', '1.0'), ('0.7 + 0.2 + 0.1 == 1.0', '0.9999999999999999')]
)
def test_check_fails_a_verifier_that_fails_a_reference_with_full_marks(
    tmp_path: Path, says: str, scored: str
) -> None:
    gym = scaffold('cents', 'function', tmp_path)
    verifier = gym / 'verifier.py'
    whole = verifier.read_text(encoding='utf-8')
    marks = "'score': 1.0 if solved else 0.0,\n        'passed': solved,"
    assert marks in whole
    given = f"'score': {scored} if solved else 0.0,\n        'passed': solved and {says},"
    verifier.write_text(whole.replace(marks, given), encoding='utf-8')
    failed = _protocol(gym)
    assert failed.status == 'fail'
    assert f'the reference scores {scored}, but the verifier does not say' in failed.details


@needs_sandbox
def test_check_names_the_script_of_a_session_that_leaves_it_out(tmp_path: Path) -> None:
    gym = scaffold('cents', 'multi-turn', tmp_path)
    verifier = gym / 'verifier.py'
    whole = verifier.read_text(encoding='utf-8')
    without = whole.replace("        'passed': solved,\n", '').replace("outcome['passed']", 'True')
    assert whole.count('passed') - without.count('passed') == 2 and _protocol(gym).passed

    verifier.write_text(without, encoding='utf-8')
    printed = _protocol(gym)
    assert printed.status == 'fail' and 'JSON has no "passed", only' in printed.details
    assert 'reading the agent' not in printed.details


@needs_sandbox
def test_an_early_return_of_a_0_may_leave_it_out(tmp_path: Path) -> None:
    gym = scaffold('cents', 'function', tmp_path)
    verifier = gym / 'verifier.py'
    whole = verifier.read_text(encoding='utf-8')
    early = "return result([], f'solution does not define a function named {ENTRY}')"
    assert early in whole
    zero = "return {'score': 0.0, 'details': 'no such function'}"
    verifier.write_text(whole.replace(early, zero), encoding='utf-8')
    assert _protocol(gym).passed


@needs_sandbox
def test_a_number_is_an_allowed_form(tmp_path: Path) -> None:
    gym = scaffold('cents', 'function', tmp_path)
    (gym / 'verifier.py').write_text(_NUMBER, encoding='utf-8')
    assert "'passed'" not in _protocol(gym).details  # What it lacks is a list of cases.


def _recorded(score: float, passed: bool, mark: bool, version: str) -> Trace:
    """A trace of an answer that scored *score*, with *mark* if DeepGym *version* took the pass from
    it."""
    metrics = {'passed_from': 'score'} if mark else None
    result = _result(score, passed=passed, exit_code=int(not passed), metrics=metrics)
    trace = _trace('t', result)
    provenance = trace.provenance.model_copy(update={'deepgym_version': version})
    trace = trace.model_copy(update={'provenance': provenance})
    return Trace.model_validate_json(trace.model_dump_json())


def _status(a: Trace, b: Trace) -> str:
    """How compare takes a task with these two attempts, whichever comes first."""
    a, b = (attempts_from_traces([trace]) for trace in (a, b))
    here, there = (compare(*pair).tasks[0].status for pair in ((a, b), (b, a)))
    assert here == there
    return here


def test_a_trace_from_before_keeps_its_verdict() -> None:
    before = _recorded(1.0, False, False, '0.8.21')
    assert not before.result.passed
    (finding,) = suspicious_success(before)
    assert 'up to 0.8.21' in finding.message


@pytest.mark.parametrize('version', ['0.8.21', '0.7.30', '0.8.21.dev3', 'not known'])
@pytest.mark.parametrize(
    ('before', 'now', 'mark', 'status'),
    [
        (1.0, 1.0, True, 'changed'),
        (1.0, 0.4, True, 'changed'),
        (1.0, 0.0, False, 'changed'),  # It leaves `passed` out for a right answer alone.
        (0.9, 1.0, True, 'compared'),  # Failed by both rules.
        (0.9, 0.4, True, 'compared'),
    ],
)
def test_neither_a_gain_nor_a_loss_is_made_up_from_two_rules(
    before: float, now: float, mark: bool, status: str, version: str
) -> None:
    """Right before and wrong now would count as failed twice, and the loss would not show."""
    old = _recorded(before, False, False, version)
    assert _status(old, _recorded(now, now == 1, mark, '0.8.22')) == status
    assert _status(old, old) == 'compared'


def test_a_checkout_after_the_last_old_release_is_a_later_one() -> None:
    """It still says 0.8.21, but a verdict with the mark can't be from before."""
    old = _recorded(1.0, False, False, '0.8.21')
    assert _status(old, _recorded(1.0, True, True, '0.8.21')) == 'changed'


@pytest.mark.parametrize('version', ['0.8.22', '0.10.0', '1.0.0'])
def test_verdicts_that_a_verifier_gave_itself_are_compared(version: str) -> None:
    """It can fail an answer with full marks, for its style say, and leave `passed` out of a 0."""
    given = _recorded(1.0, False, False, version)
    assert _status(given, _recorded(0.0, False, True, version)) == 'compared'
