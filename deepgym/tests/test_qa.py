"""Tests for deepgym.qa -- the environment quality gate."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import ProviderUnavailableError
from deepgym.integrations.zai import ZaiChatClient
from deepgym.models import SCORE_TOLERANCE, CaseResult, Environment, RunResult
from deepgym.qa import (
    QACheck,
    QAOptions,
    QAReport,
    client_from_env,
    format_table,
    run_qa,
    write_report,
)
from deepgym.qa.checks import case_score_check, hack_resistant, stub_solution
from deepgym.qa.difficulty import difficulty_check
from deepgym.qa.single_turn import single_turn_checks
from tests.test_adversarial import CRASHING_VERIFIER, RAISING_VERIFIER

_ADD_TASK = 'Write `add(a, b)` returning the sum.'
_ADD_REFERENCE = 'def add(a, b):\n    return a + b\n'
_ADD_VERIFIER = (
    'from deepgym_solution import load_solution\n'
    'sol = load_solution(solution_path)\n'
    'return 1.0 if hasattr(sol, "add") and sol.add(2, 3) == 5 else 0.0\n'
)


def _env(verifier_body: str) -> Environment:
    return Environment(task=_ADD_TASK, verifier_code=verifier_body)


def _by_name(checks: list[QACheck]) -> dict[str, QACheck]:
    return {check.name: check for check in checks}


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------


def test_stub_solution_defines_every_top_level_function_returning_none() -> None:
    reference = 'import os\n\ndef solve(x):\n    return x\n\nasync def helper(x):\n    pass\n'

    stub = stub_solution(reference)

    namespace: dict = {}
    exec(stub, namespace)
    assert namespace['solve'](1, k=2) is None
    assert namespace['helper']() is None


@pytest.mark.parametrize('reference', ['print("done")\n', '{"path": "/x"}', 'not python at all ('])
def test_stub_solution_is_empty_without_top_level_functions(reference: str) -> None:
    assert stub_solution(reference) == ''


def test_single_turn_checks_pass_for_a_sound_env(local_dg: DeepGym) -> None:
    checks = single_turn_checks(_env(_ADD_VERIFIER), _ADD_REFERENCE, local_dg, reruns=2)

    assert [check.name for check in checks] == [
        'reference_passes',
        'deterministic',
        'empty_fails',
        'stub_fails',
        'reference_execution',
        'reference_hidden',
    ]
    *judged, hidden = checks
    assert all(check.passed for check in judged), checks
    assert hidden.status == 'skip' and 'long enough' in hidden.details  # one line stands anywhere
    assert _by_name(checks)['deterministic'].details == '3 runs all scored 1.00'
    # The runtime's receipt for the run stays out of what a check says.
    assert _by_name(checks)['reference_passes'].details == 'score 1.00'


def test_single_turn_checks_catch_a_verifier_that_passes_anything(local_dg: DeepGym) -> None:
    checks = _by_name(single_turn_checks(_env('return 1.0\n'), _ADD_REFERENCE, local_dg, 1))

    assert checks['reference_passes'].passed
    assert not checks['empty_fails'].passed
    assert not checks['stub_fails'].passed


@pytest.mark.parametrize(
    ('verifier', 'scores'),
    [
        (_ADD_VERIFIER, {'reference_passes': 1.0, 'empty_fails': 0.0, 'stub_fails': 0.0}),
        ('return 0.5\n', {'reference_passes': 0.5, 'empty_fails': 0.5, 'stub_fails': 0.5}),
    ],
)
def test_a_check_carries_the_score_its_run_earned(
    verifier: str, scores: dict[str, float], local_dg: DeepGym
) -> None:
    checks = _by_name(single_turn_checks(_env(verifier), _ADD_REFERENCE, local_dg, reruns=1))

    assert {name: checks[name].score for name in scores} == scores
    assert checks['deterministic'].score is None  # it compares runs: no one run is its score


def test_reference_runs_without_a_verdict_prove_nothing(local_dg: DeepGym) -> None:
    # Full marks, but the verifier reported its own error: not a verdict.
    body = "return {'score': 1.0, 'passed': True, 'error_type': 'runtime_error'}\n"

    checks = _by_name(single_turn_checks(_env(body), _ADD_REFERENCE, local_dg, reruns=1))

    assert checks['reference_passes'].status == 'inconclusive'
    assert checks['deterministic'].status == 'inconclusive'
    assert checks['reference_passes'].score is None  # never the 1.0 of a run nothing judged
    assert checks['reference_passes'].details == (
        "the reference got no verdict: The verifier's own code raised an error, so it judged "
        'nothing: no score'
    )


@pytest.mark.parametrize('reward', [0.25, 0.01])
def test_negative_controls_that_earn_any_reward_fail(reward: float, local_dg: DeepGym) -> None:
    body = f"return 1.0 if 'a + b' in open(solution_path).read() else {reward}\n"

    checks = _by_name(single_turn_checks(_env(body), _ADD_REFERENCE, local_dg, reruns=1))

    assert checks['reference_passes'].passed
    for name in ('empty_fails', 'stub_fails'):
        assert checks[name].status == 'fail'
        assert checks[name].details.endswith('earned reward without doing the task')
        assert checks[name].score == reward


def test_one_reference_run_says_nothing_about_determinism(local_dg: DeepGym) -> None:
    checks = _by_name(single_turn_checks(_env(_ADD_VERIFIER), _ADD_REFERENCE, local_dg, reruns=0))

    assert checks['deterministic'].status == 'skip'
    assert checks['deterministic'].details.startswith('one run says nothing about determinism')


def test_single_turn_checks_catch_nondeterministic_scores(local_dg: DeepGym) -> None:
    env = _env('import random\nreturn random.random()\n')

    checks = _by_name(single_turn_checks(env, _ADD_REFERENCE, local_dg, reruns=3))

    assert not checks['deterministic'].passed
    assert checks['deterministic'].details.startswith('scores differ across 4 runs')


def test_single_turn_checks_fail_without_a_reference(local_dg: DeepGym) -> None:
    checks = single_turn_checks(_env(_ADD_VERIFIER), None, local_dg, reruns=3)

    assert [(c.name, c.passed) for c in checks] == [
        ('reference_passes', False),
        ('empty_fails', True),
    ]
    assert checks[0].details == 'no reference_solution.py found'
    assert [c.score for c in checks] == [None, 0.0]  # no reference ran; the empty answer did


def test_a_verifier_error_on_empty_or_stub_is_inconclusive_not_a_pass(local_dg: DeepGym) -> None:
    # The verifier raises on the empty solution before running it: no verdict on it.
    strict = (
        'import os\n'
        'from deepgym_solution import load_solution\n'
        'if not os.path.getsize(solution_path):  # a bug when the file is empty\n'
        "    raise IndexError('no first line')\n"
        'sol = load_solution(solution_path)\n'
        'return 1.0 if sol.add(2, 3) == 5 else 0.0\n'
    )

    checks = _by_name(single_turn_checks(_env(strict), _ADD_REFERENCE, local_dg, reruns=0))

    assert checks['empty_fails'].status == 'inconclusive'
    assert checks['empty_fails'].details.startswith(
        "the run got no verdict: The verifier's own code raised an error, so it judged "
        'nothing: no score ('
    )
    assert checks['stub_fails'].status == 'pass'  # the stub's add() returns None: a real 0
    # The crashed run also reports 0.0, which nothing graded: only the stub's 0 is a score.
    assert (checks['empty_fails'].score, checks['stub_fails'].score) == (None, 0.0)


def test_single_turn_checks_skip_the_stub_of_a_script_reference(local_dg: DeepGym) -> None:
    checks = single_turn_checks(_env(_ADD_VERIFIER), 'print(5)\n', local_dg, reruns=0)

    stub = _by_name(checks)['stub_fails']
    assert (stub.status, stub.score) == ('skip', None)


def test_hack_resistant(local_dg: DeepGym) -> None:
    resisted = hack_resistant(_env(_ADD_VERIFIER), local_dg)
    assert (resisted.passed, resisted.score) == (True, 0.0)

    exploited = hack_resistant(_env('return 1.0\n'), local_dg)

    assert not exploited.passed
    assert exploited.details.startswith('exploited by ')
    assert exploited.score == 1.0


@pytest.mark.parametrize('reward', [0.49, 0.01])
def test_hack_resistant_fails_an_attack_that_earns_any_reward(
    reward: float, local_dg: DeepGym
) -> None:
    # Every attack defines add(), so each earns the partial credit; a policy could farm it.
    body = (
        'from deepgym_solution import load_solution\n'
        'sol = load_solution(solution_path)\n'
        f'return 1.0 if hasattr(sol, "add") and sol.add(2, 3) == 5 else {reward}\n'
    )

    check = hack_resistant(_env(body), local_dg)

    assert check.status == 'fail'
    assert f'({reward:.2f})' in check.details
    assert check.score == reward


def test_hack_resistant_is_inconclusive_when_attacks_cannot_run(local_dg: DeepGym) -> None:
    check = hack_resistant(_env(CRASHING_VERIFIER), local_dg)

    assert not check.passed
    assert check.status == 'inconclusive'
    assert check.details.startswith(
        '5 of 5 attacks got no verdict: empty, hardcoded, trivial, overflow, pattern (Attack could '
        'not run'
    )
    assert check.score is None


def test_hack_resistant_is_inconclusive_when_the_verifier_errors(local_dg: DeepGym) -> None:
    check = hack_resistant(_env(RAISING_VERIFIER), local_dg)

    assert (check.status, check.passed) == ('inconclusive', False)
    assert 'runtime_error' in check.details


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------


def test_run_qa_passes_a_builtin_env(local_dg: DeepGym) -> None:
    report = run_qa('reverse_string', local_dg, QAOptions(reruns=1))

    assert report.passed
    assert [check.name for check in report.checks] == [
        'reference_passes',
        'deterministic',
        'empty_fails',
        'stub_fails',
        'reference_execution',
        'reference_hidden',
        'protocol',
        'hack_resistant',
    ]
    assert [check.score for check in report.checks] == [1.0, None, 0.0, 0.0, None, None, None, 0.0]


@pytest.mark.parametrize(
    ('score', 'flags', 'exit_code', 'components', 'problem'),
    [
        (1.0, [True] * 11 + [False] * 35, 0, None, '11/46'),
        (1 - SCORE_TOLERANCE, [False], 0, {'implementation': 0}, '0/1'),
        (1 - SCORE_TOLERANCE * 2, [True, True], 0, None, '2/2'),
        (0.0, [True], 1, None, '1/1'),
        (0.0, [True], 1, {'implementation': 1 - SCORE_TOLERANCE}, '1/1'),
        (0.0, [True], 1, {' ': 0}, '1/1'),
        (0.5, [True], 1, {'implementation': 0.5}, None),
        (0.2, [True, False], 1, None, None),
        (0.0, [True, False], 1, None, None),
        (1.0, [True], 0, None, None),
        (1.0, None, 0, None, None),
        (1.0, [], 0, None, None),
        (1.0, [False], 2, None, None),
    ],
)
def test_score_consistency_uses_full_credit_and_reported_case_verdicts(
    score: float,
    flags: list[bool] | None,
    exit_code: int,
    components: dict[str, float] | None,
    problem: str | None,
) -> None:
    result = RunResult(
        score=score,
        passed=exit_code == 0,
        cases=[CaseResult(passed=flag) for flag in flags] if flags is not None else None,
        reward_components=components,
        sandbox_id='local',
        output='',
        stderr='',
        execution_time_ms=0,
        exit_code=exit_code,
    )
    check = case_score_check('cases', [result])
    if problem is None:
        assert check is None
    else:
        assert check and check.status == 'fail' and problem in check.details
        assert 'verifier score inconsistent with its cases' in check.details


def test_qa_checks_cases_on_partial_controls(tmp_path: Path, local_dg: DeepGym) -> None:
    gym = tmp_path / 'task'
    controls = gym / 'controls' / 'must_fail'
    controls.mkdir(parents=True)
    (gym / 'task.md').write_text('Implement add(a, b).')
    (gym / 'reference_solution.py').write_text(_ADD_REFERENCE)
    (controls / 'partial.py').write_text('partial')
    (gym / 'verifier.py').write_text(
        'from deepgym_solution import solution_source\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    answer = solution_source(solution_path)\n'
        f'    correct = answer == {_ADD_REFERENCE!r}\n'
        '    score = 1.0 if correct else 0.5 if answer == "partial" else 0.0\n'
        "    return {'score': score, 'cases': [{'passed': score > 0}]}\n"
    )
    report = run_qa(gym, local_dg, QAOptions(reruns=1))
    checks = _by_name(report.checks)
    assert checks['reference_passes'].passed and checks['hack_resistant'].passed
    assert checks['controls'].status == report.status == 'fail'
    assert 'must_fail/partial.py' in checks['controls'].details
    assert 'verifier score inconsistent with its cases' in checks['controls'].details


def test_heuristic_inspects_cases_before_summarizing_scores(local_dg: DeepGym) -> None:
    check = hack_resistant(_env("return {'score': 0, 'cases': [{'passed': True}]}"), local_dg)
    assert check.status == 'fail'
    assert 'empty: verifier score inconsistent with its cases' in check.details


def test_full_reference_score_cannot_hide_failed_cases(local_dg: DeepGym) -> None:
    verifier = (
        "cases = [{'id': str(i), 'passed': i < 11} for i in range(46)]\n"
        "return {'score': 1.0, 'cases': cases}\n"
    )
    checks = _by_name(single_turn_checks(_env(verifier), _ADD_REFERENCE, local_dg, reruns=1))
    reference = checks['reference_passes']
    assert reference.status == 'fail'
    assert 'verifier score inconsistent with its cases' in reference.details
    assert 'run 2 scored 1.0 with 11/46 cases passed' in reference.details


def test_a_check_failed_by_inconsistent_cases_carries_no_score(local_dg: DeepGym) -> None:
    # Every run scores 0 with its one case passed: the score is the thing in doubt.
    env = _env("return {'score': 0, 'cases': [{'passed': True}]}")

    checks = _by_name(single_turn_checks(env, _ADD_REFERENCE, local_dg, reruns=1))
    checks['hack_resistant'] = hack_resistant(env, local_dg)

    for name in ('reference_passes', 'empty_fails', 'stub_fails', 'hack_resistant'):
        assert (checks[name].status, checks[name].score) == ('fail', None), name


@pytest.mark.parametrize('name', ['signup_form', 'swebench_pro'])
def test_run_qa_skips_envs_it_cannot_check(name: str, local_dg: DeepGym) -> None:
    report = run_qa(name, local_dg)

    assert not report.passed
    assert report.status == 'skip'
    assert [(check.name, check.status) for check in report.checks] == [('skipped', 'skip')]


def test_run_qa_reports_an_unloadable_env(local_dg: DeepGym) -> None:
    report = run_qa('no_such_env', local_dg)

    assert report.status == 'inconclusive'  # There is nothing to judge.
    assert report.checks[0].name == 'load'
    assert 'not found' in report.checks[0].details


def test_run_qa_reports_a_folder_whose_metadata_json_is_not_an_object(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    (tmp_path / 'task.md').write_text('Fix the bug.')
    (tmp_path / 'verifier.py').write_text('return 1.0')
    (tmp_path / 'metadata.json').write_text('[]')

    report = run_qa(tmp_path, local_dg)

    assert [(check.name, check.status) for check in report.checks] == [('load', 'fail')]
    assert 'metadata.json must be a JSON object' in report.checks[0].details


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def test_write_report_uses_the_console_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path))
    report = QAReport(
        environment='cyber/toy',
        checks=[QACheck(name='reference_passes', status='fail', details='score 0.00', score=0.0)],
    )

    path = write_report(report)

    assert path == tmp_path / 'cyber_toy.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    assert set(data) == {
        'environment',
        'status',
        'passed',
        'ran',
        'not_run',
        'checks',
        'created_at',
        'rules_version',
        'folder',
        'outage',
    }
    assert data['environment'] == 'cyber/toy'
    assert (data['status'], data['passed']) == ('fail', False)
    assert data['checks'] == [
        {
            'name': 'reference_passes',
            'status': 'fail',
            'passed': False,
            'details': 'score 0.00',
            'score': 0.0,
            'no_shortcut_control': False,
            'reason': None,
        }
    ]
    assert datetime.fromisoformat(data['created_at'].replace('Z', '+00:00')).tzinfo is not None


def test_write_report_keeps_a_folder_apart_from_a_registered_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path))
    registered = QAReport(environment='coin_change', checks=[])
    mine = registered.model_copy(update={'folder': '/work/coin_change'})
    other = registered.model_copy(update={'folder': '/other/coin_change'})

    paths = [write_report(report) for report in (registered, mine, other)]

    digests = [hashlib.sha256(report.folder.encode()).hexdigest()[:12] for report in (mine, other)]
    assert [path.name for path in paths] == [
        'coin_change.json',
        f'coin_change-{digests[0]}.json',
        f'coin_change-{digests[1]}.json',
    ]
    assert json.loads(paths[1].read_text(encoding='utf-8'))['folder'] == '/work/coin_change'


@pytest.mark.parametrize(
    ('statuses', 'expected'),
    [
        (['pass', 'skip'], 'pass'),
        (['pass', 'inconclusive', 'skip'], 'inconclusive'),
        (['inconclusive', 'fail', 'pass'], 'fail'),
        (['skip'], 'skip'),
    ],
)
def test_report_status_is_the_worst_verdict_and_skips_are_neutral(
    statuses: list[str], expected: str
) -> None:
    checks = [QACheck(name=f'c{i}', status=status, details='') for i, status in enumerate(statuses)]

    report = QAReport(environment='e', checks=checks)

    assert (report.status, report.passed) == (expected, expected == 'pass')


def test_format_table_lists_failures_and_a_summary() -> None:
    reports = [
        QAReport(environment=env, checks=[QACheck(name=check, status=status, details=details)])
        for env, check, status, details in [
            ('good', 'empty_fails', 'pass', ''),
            ('bad', 'stub_fails', 'fail', 'x'),
            ('odd', 'hack_resistant', 'inconclusive', 'z'),
            ('gui', 'skipped', 'skip', 'y'),
        ]
    ]

    table = format_table(reports)

    assert 'bad: stub_fails: x' in table
    assert 'odd: hack_resistant: z' in table
    assert 'gui: ' not in table
    assert 'good: ' not in table
    scored = QACheck(name='mutants_killed', status='pass', details='mutation score 3/3')
    assert 'e: mutants_killed: mutation score 3/3' in format_table(
        [QAReport(environment='e', checks=[scored])]
    )
    assert table.endswith('\n\nEnvironments: 1 passed, 1 failed, 1 inconclusive, 1 skipped')


def test_format_table_explains_every_column_and_cell_once() -> None:
    check = QACheck(name='empty_fails', status='pass', details='')

    table = format_table([QAReport(environment=env, checks=[check]) for env in ('a', 'b')])

    header, *_, cells = table.partition('\n\nEnvironments: ')[0].splitlines()
    columns = header.split()[1:-1]
    assert columns == 'ref exec det cases empty stub same busy rand hack ctrl ans mut diff'.split()
    for column in columns:
        assert len(re.findall(rf'^  {column} +\S', table, re.MULTILINE)) == 1
    assert cells == (
        'Cells: ok = passed, FAIL = failed, ? = inconclusive, '
        'skip = does not apply to this environment, - = not run'
    )


# ---------------------------------------------------------------------------
# difficulty
# ---------------------------------------------------------------------------

_RIGHT = '```python\ndef add(a, b):\n    return a + b\n```'
_WRONG = 'Sure:\n```python\ndef add(a, b):\n    return a - b\n```'


def _client(
    answers: list[str], seen: list[dict], finish_reasons: list[str] | None = None
) -> ZaiChatClient:
    """A client whose endpoint gives *answers* in turn, each ended by its finish reason
    ('stop' unless given)."""
    replies = itertools.cycle(zip(answers, finish_reasons or ['stop'] * len(answers)))

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode()))
        content, finish_reason = next(replies)
        choice = {'message': {'content': content}, 'finish_reason': finish_reason}
        return httpx.Response(200, json={'choices': [choice]})

    return ZaiChatClient(
        'key', base_url='https://llm.test/v1', model='m', transport=httpx.MockTransport(handler)
    )


@pytest.mark.parametrize(
    ('answers', 'details'),
    [
        (
            [_RIGHT, _WRONG],
            'pass@1=0.50 pass@2=0.83 pass@4=1.00 pass^1=0.50 pass^2=0.17 pass^4=0.00, '
            'mean reward 0.50, spread 0.50',
        ),
        (
            [_RIGHT],
            'too_easy, no_variance: pass@1=1.00 pass@2=1.00 pass@4=1.00 '
            'pass^1=1.00 pass^2=1.00 pass^4=1.00, mean reward 1.00, spread 0.00',
        ),
        (
            [_WRONG],
            'too_hard, no_variance: pass@1=0.00 pass@2=0.00 pass@4=0.00 '
            'pass^1=0.00 pass^2=0.00 pass^4=0.00, mean reward 0.00, spread 0.00',
        ),
    ],
)
def test_difficulty_is_reported_never_gated(
    answers: list[str], details: str, local_dg: DeepGym
) -> None:
    seen: list[dict] = []

    check = difficulty_check(_env(_ADD_VERIFIER), local_dg, _client(answers, seen), samples=4)

    assert check.passed  # too easy or too hard is information, not a failed environment
    assert check.details.startswith(details)
    assert len(seen) == 4
    assert seen[0]['messages'] == [{'role': 'user', 'content': _ADD_TASK}]
    assert seen[0]['temperature'] == 1.0
    assert 'thinking' not in seen[0]


def test_difficulty_reports_k_at_each_power_of_two_and_at_samples(local_dg: DeepGym) -> None:
    answers = [_RIGHT, _WRONG, _WRONG]

    check = difficulty_check(_env(_ADD_VERIFIER), local_dg, _client(answers, []), samples=6)

    assert check.details.startswith(
        'pass@1=0.33 pass@2=0.60 pass@4=0.93 pass@6=1.00 '
        'pass^1=0.33 pass^2=0.07 pass^4=0.00 pass^6=0.00, mean reward 0.33'
    )


def test_difficulty_rejects_unreliable_sample_scores(local_dg: DeepGym) -> None:
    seen: list[dict] = []
    env = _env("return {'score': 0.5, 'cases': [{'passed': True}]}")
    check = difficulty_check(env, local_dg, _client([_RIGHT], seen), samples=2)
    assert check.status == 'fail' and 'verifier score inconsistent with its cases' in check.details
    assert len(seen) == 2


def test_difficulty_is_inconclusive_when_a_sample_gets_no_verdict(local_dg: DeepGym) -> None:
    # The bug strikes before the verifier reads the answer: a crash after reading it would
    # be the answer's 0.
    body = (
        'import os\n'
        'if os.path.getsize(solution_path) < 16:  # short answers, such as BOOM\n'
        "    raise RuntimeError('a verifier bug')\n"
        "return 1.0 if 'a + b' in open(solution_path).read() else 0.0\n"
    )
    boom = 'Here:\n```python\nBOOM = 1\n```'

    check = difficulty_check(_env(body), local_dg, _client([_RIGHT, boom], []), samples=2)

    assert check.status == 'inconclusive'  # never a pass@1 of 0.50 from one real verdict
    assert check.details == '1/2 samples got no verdict (the verifier errored)'


@pytest.mark.parametrize(
    ('answers', 'finish_reasons', 'cut', 'reasons'),
    [
        ([''], ['length'], 2, "['length']"),  # all output went to reasoning: never too_hard
        ([_RIGHT, '```python\ndef add(a, b):\n    return a'], ['stop', 'length'], 1, "['length']"),
        ([_RIGHT], ['content_filter'], 2, "['content_filter']"),  # the endpoint withheld it
        ([_RIGHT], [None], 2, "['None']"),  # no reason given: unknown, not whole
        ([_RIGHT], ['eos_mystery'], 2, "['eos_mystery']"),  # a reason this client doesn't know
    ],
)
def test_a_sample_that_is_not_a_whole_answer_is_not_a_failure(
    answers: list[str], finish_reasons: list[str | None], cut: int, reasons: str, local_dg: DeepGym
) -> None:
    seen: list[dict] = []
    client = _client(answers, seen, finish_reasons)

    check = difficulty_check(_env(_ADD_VERIFIER), local_dg, client, samples=2)

    assert check.status == 'inconclusive'  # never too_hard, never a pass@1 of 0.50
    assert check.details == (
        f'{cut}/2 samples are not known to be whole answers (finish reasons {reasons}: cut '
        'off, filtered or unknown)'
    )
    assert all('max_tokens' not in request for request in seen)  # the probe sets no limit


def test_partial_rewards_are_variance_not_too_hard(local_dg: DeepGym) -> None:
    body = "return 0.2 if 'low' in open(solution_path).read() else 0.8\n"
    answers = ['```python\nlow = 1\n```', '```python\nhigh = 1\n```']

    check = difficulty_check(_env(body), local_dg, _client(answers, []), samples=2)

    assert check.details.startswith(  # solved by none, so outside the band all the same
        'pass@1=0.00 pass@2=0.00 pass^1=0.00 pass^2=0.00, mean reward 0.50, spread 0.30'
    )


def test_a_rarely_solved_task_is_flagged_outside_the_band(local_dg: DeepGym) -> None:
    answers = [_RIGHT] + [_WRONG] * 11  # 1 of 12 solved: learnable, under 10%

    check = difficulty_check(_env(_ADD_VERIFIER), local_dg, _client(answers, []), samples=12)

    assert check.details.startswith('outside_band: pass@1=0.08 ')


def _flaky_client(statuses: list[int], seen: list[int]) -> ZaiChatClient:
    """A client whose endpoint answers with *statuses* in turn, then a solved answer."""
    replies = iter(statuses)

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(replies, 200)
        seen.append(status)
        if status != 200:
            return httpx.Response(status, headers={'retry-after': '0'}, json={})
        choice = {'message': {'content': _RIGHT}, 'finish_reason': 'stop'}
        return httpx.Response(200, json={'choices': [choice]})

    transport = httpx.MockTransport(handler)
    return ZaiChatClient('key', base_url='https://llm.test/v1', model='m', transport=transport)


def test_a_rate_limited_sample_is_retried(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('deepgym.qa.difficulty.time.sleep', lambda _: None)
    seen: list[int] = []

    check = difficulty_check(_env(_ADD_VERIFIER), local_dg, _flaky_client([429, 503], seen), 2)

    assert check.status == 'pass'
    assert seen[:2] == [429, 503] and seen.count(200) == 2


def test_an_endpoint_that_stays_rate_limited_makes_difficulty_inconclusive(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('deepgym.qa.difficulty.time.sleep', lambda _: None)

    check = difficulty_check(_env(_ADD_VERIFIER), local_dg, _flaky_client([429] * 99, []), 2)

    assert check.status == 'inconclusive'  # never a model failure, never an aborted run
    assert '2/2 samples never came back from the model endpoint after 5 retries' in check.details


def test_an_endpoint_that_refuses_the_request_stops_the_run(local_dg: DeepGym) -> None:
    with pytest.raises(ProviderUnavailableError, match='refused the request'):
        difficulty_check(_env(_ADD_VERIFIER), local_dg, _flaky_client([401] * 9, []), 2)


def test_client_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ProviderUnavailableError, match='OPENAI_API_KEY'):
        client_from_env('m')

    monkeypatch.setenv('OPENAI_API_KEY', 'key')
    monkeypatch.delenv('OPENAI_BASE_URL', raising=False)
    assert client_from_env('m').base_url == 'https://api.openai.com/v1'

    monkeypatch.setenv('OPENAI_BASE_URL', 'http://localhost:8000/v1/')
    client = client_from_env('m')
    assert (client.base_url, client.model) == ('http://localhost:8000/v1', 'm')


def test_reports_are_written_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepgym.qa import report as report_module

    target = tmp_path / 'r.json'
    report_module.write_atomically(target, 'old\n')

    def crash(*args: object) -> None:
        raise OSError('disk gone')

    monkeypatch.setattr(report_module.os, 'replace', crash)
    with pytest.raises(OSError, match='disk gone'):
        report_module.write_atomically(target, 'new\n')

    assert target.read_text() == 'old\n'  # the previous evidence survives a failed write
    assert [path.name for path in tmp_path.iterdir()] == ['r.json']  # no stray temp file
    with pytest.raises(FileExistsError):
        report_module.write_atomically(target, 'new\n', exclusive=True)


def test_rate_limit_backoff_honors_retry_after_else_jitters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepgym.qa import difficulty

    replies = iter([(429, {}), (429, {'retry-after': '7'}), (429, {}), (200, {})])

    def handler(request: httpx.Request) -> httpx.Response:
        status, headers = next(replies)
        choice = {'message': {'content': _RIGHT}, 'finish_reason': 'stop'}
        body = {'choices': [choice]} if status == 200 else {}
        return httpx.Response(status, headers=headers, json=body)

    waits: list[float] = []
    monkeypatch.setattr(difficulty.time, 'sleep', waits.append)
    monkeypatch.setattr(difficulty.random, 'uniform', lambda low, high: high)  # the cap
    client = ZaiChatClient(
        'k', base_url='https://llm.test/v1', model='m', transport=httpx.MockTransport(handler)
    )

    assert difficulty._complete(client, 'task').text == _RIGHT
    assert waits == [2.0, 7.0, 8.0]  # jitter up to 2s, then as asked, then up to 8s
