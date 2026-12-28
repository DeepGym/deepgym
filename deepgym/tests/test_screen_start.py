"""`deepgym screen` grades each task's untouched start state before it spends a model attempt.

No model is called: the attempts are stand-ins, and the start states are graded in local mode.
"""

import json
from functools import partial
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, CaseResult, MultiTurnEnvironment, RunResult
from deepgym.qa.checks import episode
from deepgym.registry import load_environment_dir
from deepgym.screen import ScreenAttempt, Task
from deepgym.screen_batch import Spend
from deepgym.screen_start import StartState, grade_start_state
from tests.test_factory import _cli
from tests.test_qa_slow_machine import give_calls_a_second
from tests.test_screen_batch import WAIT, closing, recorded, screen

FAILED = 'the verifier failed on the untouched start state'
UNFINISHED = 'the verifier did not finish on the untouched start state'
SOLVED = 'the task is solved before the agent acts'
RELAY = ['--agent', 'claude-code', '--mode', 'e2b', '--host-relay']

pytestmark = pytest.mark.usefixtures('keys')


def _prints_details_as_a_dict(reads: str) -> str:
    """A session's final verifier that reads the work with *reads* and passes whatever it
    saw, but prints its details as a dict, not a string, so its verdict never parses."""
    return (
        f'import json, os\nseen = {reads}\n'
        "print(json.dumps({'score': float(bool(seen)), 'passed': bool(seen),"
        " 'details': {'seen': seen}}))\n"
    )


DETAILS_DICT = _prints_details_as_a_dict(
    "open('answer.txt').read() if os.path.exists('answer.txt') else ''"
)
READS_START_FILE = _prints_details_as_a_dict("open('notes.txt').read()")
LISTS_WORK_FOLDER = _prints_details_as_a_dict("sorted(os.listdir('.'))")
ZERO_VERDICT = "import json\nprint(json.dumps({'score': 0.0, 'passed': False}))\n"
ENVS = f"""
from deepgym import Environment, MultiTurnEnvironment

BROKEN = Environment(task='broken', verifier_code="raise RuntimeError('no network for its tools')")
HANGS = Environment(task='hangs', verifier_code='import time\\ntime.sleep(30)', timeout=1)
SOLVED = Environment(task='solved', verifier_code='return 1.0')
OPEN = Environment(task='open', verifier_code='return 0.0')
READS_THEN_CRASHES = Environment(
    task='reads then crashes',
    verifier_code="open(solution_path).read()\\nraise RuntimeError('no network for its tools')",
)
DETAILS_DICT = MultiTurnEnvironment(
    task='Write answer.txt.', final_verifier_code={DETAILS_DICT!r}, cli_provider_egress=True
)
READS_START_FILE = MultiTurnEnvironment(
    task='Edit notes.txt.', files={{'notes.txt': 'draft'}}, cli_provider_egress=True,
    final_verifier_code={READS_START_FILE!r},
)
LISTS_WORK_FOLDER = MultiTurnEnvironment(
    task='Add a file.', files={{'notes.txt': 'draft'}}, cli_provider_egress=True,
    final_verifier_code={LISTS_WORK_FOLDER!r},
)
CLI_ONLY = MultiTurnEnvironment(
    task='cli only', final_verifier_code={ZERO_VERDICT!r}, cli_provider_egress=True,
    allowed_actions=frozenset({{'cli'}}),
)
"""


def _graded(
    score: float = 0.0,
    *,
    error_type: str | None = None,
    exit_code: int = 0,
    output: str = 'why',
    cases: list[CaseResult] | None = None,
) -> RunResult:
    return RunResult(
        score=score,
        passed=score == 1.0,
        output=output,
        stderr='',
        exit_code=exit_code,
        execution_time_ms=1.0,
        sandbox_id='box',
        error_type=error_type,
        cases=cases,
    )


@pytest.mark.parametrize(
    ('result', 'stopped'),
    [
        (_graded(), None),
        (_graded(0.5), None),
        (_graded(error_type='solution_error'), None),  # the empty answer's own fault
        (_graded(error_type='invalid_patch'), None),
        (_graded(1.0), SOLVED),
        (_graded(error_type='solution_timeout'), f'{UNFINISHED}: why'),
        # One call of the untouched code hung, and the verifier finished: it graded each case.
        (_graded(error_type='solution_timeout', cases=[CaseResult(id='a', passed=False)]), None),
        (_graded(error_type='timeout', exit_code=1), f'{UNFINISHED}: why'),
        (_graded(error_type='runtime_error', exit_code=1), f'{FAILED}: runtime_error: why'),
        (_graded(exit_code=2), f'{FAILED}: verifier_error: why'),
        (_graded(error_type='policy_sandbox_failure'), f'{FAILED}: policy_sandbox_failure: why'),
        (_graded(error_type='test_infra_tampering'), f'{FAILED}: test_infra_tampering: why'),
        (
            _graded(error_type='sandbox_error', exit_code=1),
            'the sandbox failed on the untouched start state: why',
        ),
    ],
)
def test_a_start_state_stops_a_task_it_cannot_grade_or_finds_solved(
    result: RunResult, stopped: str | None
) -> None:
    state = StartState.from_result(result)

    assert state.stopped == stopped
    graded = (result.score, result.passed) if result.has_verdict else (None, None)
    assert (state.score, state.passed, state.error_type) == (*graded, result.error_type)


def test_a_start_state_keeps_its_details_redacted_as_a_trace_keeps_its_error() -> None:
    token = 'ghp_' + 'A1b2C3d4E5' * 4
    result = _graded(error_type='runtime_error', exit_code=1, output=f'fetch with {token}')

    state = StartState.from_result(result)

    assert state.details == 'fetch with [REDACTED]'
    assert state.stopped == f'{FAILED}: runtime_error: fetch with [REDACTED]'


def _screen_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: list[str], *options: str
) -> tuple[list[dict], list[tuple[str, int]]]:
    """Screen the tasks of :data:`ENVS` named *names*, two stand-in attempts each, and
    return the report's task rows and the attempts that ran."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    Path('envs.py').write_text(ENVS, encoding='utf-8')
    calls: list[tuple[str, int]] = []

    def attempt(env: Task, model: str, number: int) -> ScreenAttempt:
        calls.append((env.task, number))
        return recorded(env, model, number)

    monkeypatch.setattr('deepgym.screen_runner.make_runner', lambda *a, **kw: attempt)
    tasks = [f'envs.py:{name}' for name in names]
    code = _cli('screen', *tasks, '--model', 'fake-model', '--attempts', '2', *options)
    assert code == (0 if calls else 2)  # each attempt has a score; without one nothing was measured
    header, *rows, summary = map(json.loads, Path('screen.jsonl').read_text().splitlines())
    assert (header['schema_version'], summary['attempts']) == (4, len(calls))
    return rows, calls


def test_screen_spends_no_attempt_on_a_task_whose_start_state_fails_hangs_or_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local = ['--mode', 'local', '--allow-local-exec', '--concurrency', '4']
    names = ['BROKEN', 'HANGS', 'SOLVED', 'OPEN', 'READS_THEN_CRASHES']
    rows, calls = _screen_cli(tmp_path, monkeypatch, names, *local)

    assert sorted(calls) == [
        ('open', 1),
        ('open', 2),
        ('reads then crashes', 1),
        ('reads then crashes', 2),
    ]
    states = {row['task_id'].rsplit(':', 1)[1]: row['start_state'] for row in rows}
    assert states['BROKEN']['stopped'].startswith(
        f'{FAILED}: runtime_error: Verifier error: RuntimeError: no network for its tools'
    )
    assert states['HANGS']['stopped'] == f'{UNFINISHED}: Local verifier exceeded 1s'
    assert (states['SOLVED']['stopped'], states['SOLVED']['score']) == (SOLVED, 1.0)
    assert states['OPEN'] == {
        'score': 0.0,
        'passed': False,
        'error_type': None,
        'details': '',
        'stopped': None,
    }
    assert [row['attempts'] for row in rows if row['start_state']['stopped']] == [[], [], []]
    shown = capsys.readouterr().out
    assert f'envs.py:SOLVED\tstopped: {SOLVED}\n' in shown
    assert '\treward_variance=0.0\tstart_state=0.0\n' in shown  # OPEN's, whose attempts ran
    # A verifier that crashes once it read the empty answer goes on, its fault on its line.
    assert '\treward_variance=0.0\tstart_state=0.0 (solution_error)\n' in shown


def test_skipping_the_start_state_spends_attempts_on_a_task_that_is_already_solved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = ['--mode', 'local', '--allow-local-exec', '--skip-start-state']
    (row,), calls = _screen_cli(tmp_path, monkeypatch, ['SOLVED'], *local)

    assert sorted(calls) == [('solved', 1), ('solved', 2)] and row['start_state'] is None


def test_a_session_whose_verifier_prints_details_as_a_dict_stops_before_any_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    local_dg: DeepGym,
) -> None:
    monkeypatch.setattr('deepgym.DeepGym', lambda mode: local_dg)  # grades where E2B would
    # Each reads the work first: a file that is missing, one the start state has, the folder.
    names = ['DETAILS_DICT', 'READS_START_FILE', 'LISTS_WORK_FOLDER']
    rows, calls = _screen_cli(tmp_path, monkeypatch, names, *RELAY)

    assert calls == [] and [row['attempts'] for row in rows] == [[], [], []]
    reason = f'{FAILED}: verifier_error: Failed to parse verifier JSON'
    shown = capsys.readouterr().out
    for row in rows:
        assert row['start_state']['stopped'].startswith(reason)
        assert 'details\n  Input should be a valid string' in row['start_state']['details']
        assert f'{row["task_id"]}\tstopped: {reason}' in shown

    # The score rule is unchanged: an agent that acts, and so breaks the verifier, gets a 0.
    env = MultiTurnEnvironment(task='Write answer.txt.', final_verifier_code=DETAILS_DICT)
    acted = episode(env, [Action(action_type='bash', content='echo done > answer.txt')], local_dg)
    assert (acted.has_verdict, acted.score, acted.error_type) == (True, 0.0, 'solution_error')


def test_a_session_that_allows_only_cli_actions_runs_its_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    monkeypatch.setattr('deepgym.DeepGym', lambda mode: local_dg)  # grades where E2B would
    (row,), calls = _screen_cli(tmp_path, monkeypatch, ['CLI_ONLY'], *RELAY)

    assert sorted(calls) == [('cli only', 1), ('cli only', 2)]
    assert (row['start_state']['score'], row['start_state']['stopped']) == (0.0, None)


def test_a_session_verifier_out_of_time_on_the_start_state_did_not_finish(
    local_dg: DeepGym,
) -> None:
    reads_then_hangs = "import time\nopen('notes.txt').read()\ntime.sleep(30)\n"
    env = MultiTurnEnvironment(
        task='Edit notes.txt.',
        files={'notes.txt': 'draft\n'},
        final_verifier_code=reads_then_hangs,
        timeout_per_step=1,
    )

    state = grade_start_state(local_dg, env)

    assert (state.score, state.error_type) == (None, 'timeout')
    assert state.stopped == f'{UNFINISHED}: {state.details}'


def test_a_start_state_whose_code_hangs_on_one_input_is_screened(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('gym', 'multi-turn', tmp_path)
    give_calls_a_second(gym)
    shipped = (gym / 'amounts.py').read_text(encoding='utf-8')
    hangs = "while amount == '42':\n        pass\n    return int("
    (gym / 'amounts.py').write_text(shipped.replace('return int(', hangs), encoding='utf-8')

    state = grade_start_state(local_dg, load_environment_dir(gym))

    assert (state.score, state.error_type, state.stopped) == (0.0, 'solution_timeout', None)


def _no_attempt(env: Task, model: str, number: int) -> ScreenAttempt:
    pytest.fail('an attempt started on a task its start state stopped')


def test_a_gated_task_stopped_by_its_start_state_is_unresolved(local_dg: DeepGym) -> None:
    grade = partial(grade_start_state, local_dg)  # each task's verifier passes an empty answer
    (row,) = screen(['a'], _no_attempt, concurrency=1, gate=True, grade_start=grade)

    assert row['gate']['decision'] == 'unresolved'
    assert (row['start_state']['stopped'], row['attempts']) == (SOLVED, [])


@pytest.mark.parametrize('failure', [OSError('disk full'), KeyboardInterrupt()])
def test_a_screen_that_fails_grading_a_start_state_grades_no_further_one(
    monkeypatch: pytest.MonkeyPatch, failure: BaseException
) -> None:
    graded: list[str] = []
    spend = Spend()
    closed = closing(spend, monkeypatch)

    def grade(env: Task) -> StartState:
        graded.append(env.task)
        if env.task == 'first':
            raise failure
        assert closed.wait(WAIT)  # the next in line may start before the screen sees the failure
        return StartState.from_result(_graded())

    tasks = ['first', 'second', 'third']
    with pytest.raises(type(failure)):
        screen(tasks, _no_attempt, concurrency=1, spend=spend, grade_start=grade)

    assert graded in (['first'], ['first', 'second'])  # never the third
