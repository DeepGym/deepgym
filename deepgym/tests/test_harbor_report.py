"""The report that a Harbor task's tests leave beside the reward becomes the run's cases. It is only
told: the reward comes through whatever that file is, and says the same score."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from deepgym import AsyncRewardFunction, DeepGym, RewardFunction
from deepgym.gym import DeepGymEnv
from deepgym.harbor import HarborEnvironment, HarborTask, report_reader
from deepgym.harbor.report_file import Report, look_for_reward, read_left, with_remark
from deepgym.models import BatchResult, CaseResult, RunResult
from deepgym.sandboxes import ExecResult, SandboxDiedError
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _box

PASSED = {'name': 'test_x.py::test_a', 'status': 'passed', 'duration': 1}
FAILED = {
    'name': 'test_x.py::test_b',
    'status': 'failed',
    'message': 'The test failed in the call phase due to an assertion error',
    'trace': 'def test_b():\n>   assert 6 == 4\nE   assert 6 == 4\nE    +  where 6 = total([4])',
}


def _report(*tests: object) -> bytes:
    return json.dumps({'results': {'tool': {'name': 'pytest'}, 'tests': tests}}).encode()


class Left:
    """A folder as the tests left it, and a sandbox whose commands a real shell runs."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.commands = folder, 0

    def exec_trusted(self, command: str, timeout: float) -> ExecResult:
        self.commands += 1
        # A Mac has no `timeout`. A sandbox's output is stdout, then stderr.
        ran = subprocess.run(
            ['sh', '-c', command.replace('timeout -k 1 15 ', '')], capture_output=True, text=True
        )
        return ExecResult(ran.returncode, ran.stdout + ran.stderr)

    def read(self) -> tuple[ExecResult, Report]:
        return read_left(self, str(self.folder))  # type: ignore[arg-type]


@pytest.fixture
def left(tmp_path: Path) -> Left:
    (tmp_path / 'reward.txt').write_text('1\n')
    return Left(tmp_path)


def test_each_test_that_ran_is_a_case_with_its_reason(left: Left) -> None:
    skipped = {'name': 'test_x.py::test_c', 'status': 'skipped'}
    other = {'name': 'adds', 'suite': ['shop', 'total'], 'status': 'other', 'message': 'no stock'}
    bare = {'name': 'b', 'suite': 'shop', 'status': 'failed', 'trace': 'line 3: boom'}
    (left.folder / 'ctrf.json').write_bytes(_report(PASSED, FAILED, skipped, other, bare))

    listing, report = left.read()

    assert listing == ExecResult(0, 'reward.txt\n1\n') and left.commands == 1
    assert [(c.id, c.passed, c.score, c.actual_summary, c.error) for c in report.cases or ()] == [
        ('test_x.py::test_a', True, 1.0, 'passed', None),
        ('test_x.py::test_b', False, 0.0, 'failed', 'assert 6 == 4\n+  where 6 = total([4])'),
        ('shop > total > adds', False, 0.0, 'other', 'no stock'),
        ('shop > b', False, 0.0, 'failed', 'line 3: boom'),
    ]


def test_a_suite_that_the_name_holds_already_is_left_out(left: Left) -> None:
    """pytest-json-ctrf writes the suites since 0.6, and the same names as before."""
    name = 'sub/test_cart.py::TestCart::test_total'
    in_a_class = {'name': name, 'suite': ['sub/test_cart.py', 'TestCart'], 'status': 'passed'}
    in_part = {'name': 'total of one', 'suite': ['shop', 'total'], 'status': 'passed'}
    (left.folder / 'ctrf.json').write_bytes(_report(in_a_class, in_part))
    assert [c.id for c in left.read()[1].cases or ()] == [name, 'shop > total > total of one']


def test_without_a_report_there_are_no_cases_and_nothing_is_said(left: Left) -> None:
    listing, report = left.read()
    assert (listing.output, report) == ('reward.txt\n1\n', Report()) and left.commands == 1
    assert with_remark('reward.txt: 1', report, 1.0) == 'reward.txt: 1'


def _link(path: Path) -> None:
    path.symlink_to('/etc/passwd')


def _huge(path: Path) -> None:
    with path.open('wb') as file:
        file.truncate(5 << 30)


@pytest.mark.parametrize(
    ('make', 'problem'),
    [
        (_link, 'it is a link'),
        (lambda path: path.symlink_to('/not/there'), 'it is a link'),
        (os.mkfifo, 'it is no file'),
        (Path.mkdir, 'it is no file'),
        (_huge, 'it has more than 64 MB'),
        (lambda path: path.write_bytes(b''), 'it is not in the Common Test Report Format (JSON'),
        (lambda path: path.write_bytes(b'\xff{'), 'it is not in the Common Test Report Format (Un'),
        (lambda path: path.write_bytes(b'[' * 200_000), 'it is not in the Common Test Report F'),
        (lambda path: path.write_bytes(b'[1]'), 'it is not in the Common Test Report Format (Type'),
        (lambda path: path.write_bytes(_report(5)), 'it is not in the Common Test Report Format'),
        (
            lambda path: path.write_bytes(_report({'name': 5, 'status': 'failed'})),
            'it is not in the Common Test Report Format (TypeError)',
        ),
        (
            lambda path: path.write_bytes(_report({'name': 'a', 'status': ['failed']})),
            'it is not in the Common Test Report Format (TypeError)',
        ),
    ],
    ids=[
        *('link', 'dangling link', 'pipe', 'folder', '5 GB', 'empty', 'no text', 'deep', 'a list'),
        *('a number as a test', 'a number as a name', 'a list as a status'),
    ],
)
def test_the_reward_comes_through_whatever_the_other_file_is(
    left: Left, make: object, problem: str
) -> None:
    make(left.folder / 'ctrf.json')  # type: ignore[operator]
    listing, report = left.read()
    assert listing == ExecResult(0, 'reward.txt\n1\n')
    assert report.cases is None and report.problem.startswith(problem)
    said = with_remark('reward.txt: 1', report, 1.0)
    assert said.startswith(f"reward.txt: 1\nThe tests' report, ctrf.json, is not shown: {problem}")


def test_a_report_of_too_many_tests_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(report_reader, 'MAX_TESTS', 2)
    (tmp_path / 'ctrf.json').write_bytes(_report(PASSED, FAILED, FAILED))
    told = report_reader.told(str(tmp_path / 'ctrf.json'))
    assert told == {'problem': 'it lists 3 tests, more than 2'}


def test_half_an_emoji_in_a_name_can_be_written_to_a_trace(left: Left) -> None:
    (left.folder / 'ctrf.json').write_bytes(
        b'{"results": {"tests": [{"name": "\\ud83d", "status": "failed"}]}}'
    )
    (case,) = left.read()[1].cases or ()
    assert case.id == '\\ud83d' and case.model_dump_json()


@pytest.mark.parametrize('output', ['reward.txt\n1\n', 'reward.txt\n1\ndeepgym: the rep'])
def test_a_reward_whose_output_was_cut_is_read_again_alone(output: str) -> None:
    commands = []

    def exec_(command: str, timeout: float) -> ExecResult:
        commands.append(command)
        return ExecResult(0, output if len(commands) == 1 else 'reward.txt\n1\n')

    listing, report = read_left(SimpleNamespace(exec_trusted=exec_), '/logs/verifier')
    assert (listing.output, report) == ('reward.txt\n1\n', Report())
    assert 'ctrf' in commands[0] and 'ctrf' not in commands[1]


def test_a_reader_that_is_stopped_costs_only_the_report() -> None:
    said = 'reward.txt\n1\n\ndeepgym: the report of the tests\n{"tests": [["a", "fai{}\n'
    box = SimpleNamespace(exec_trusted=lambda command, timeout: ExecResult(0, said))
    listing, report = read_left(box, '/logs/verifier')
    assert (listing.output, report) == ('reward.txt\n1\n', Report(problem='it could not be read'))


def test_the_error_of_a_reward_that_cannot_be_read_stays_with_it(left: Left) -> None:
    (left.folder / 'reward.txt').chmod(0)
    (left.folder / 'ctrf.json').write_bytes(_report(PASSED))
    if os.geteuid() == 0:
        pytest.skip('root reads any file')
    listing, report = left.read()
    assert listing.exit_code != 0 and 'denied' in listing.output and len(report.cases or ()) == 1


def test_after_an_abnormal_end_an_error_of_the_look_changes_nothing() -> None:
    def died(command: str, timeout: float) -> ExecResult:
        raise SandboxDiedError('gone')

    assert look_for_reward(SimpleNamespace(exec_trusted=died), '/logs') == (None, Report())


READ_REWARD = 'for name in reward.json'


def _run(
    dg: DeepGym, monkeypatch: pytest.MonkeyPatch, reward: str, tests: list | None
) -> RunResult:
    """A run of the hello task whose tests leave *reward* and a report of *tests*."""
    told = '' if tests is None else json.dumps({'tests': tests})
    listing = f'{reward}\ndeepgym: the report of the tests\n{told}\n'
    boxes = iter((_box(_ENCODED), _box((READ_REWARD, listing))))
    monkeypatch.setattr(dg, 'open_sandbox', lambda env: next(boxes))
    return dg.run(HarborEnvironment.from_task(HarborTask.from_dir(HELLO)), 'true')


GOOD, BAD = ['test_a', 'passed', ''], ['test_b', 'failed', 'assert 6 == 4']


@pytest.mark.parametrize(
    ('reward', 'tests', 'score', 'said'),
    [
        ('reward.txt\n0\n', [GOOD, BAD], 0.0, None),
        ('reward.txt\n1\n', [GOOD], 1.0, None),
        ('reward.txt\n1\n', None, 1.0, None),
        (
            'reward.txt\n1\n',
            [GOOD, BAD],
            1.0,
            "1 of 2 tests failed in the tests' report, first 'test_b'. The task gives full marks "
            'all the same.',
        ),
        (
            'reward.txt\n0\n',
            [GOOD],
            0.0,
            "No test failed in the tests' report, 1 of 1 passed. The lower reward has another "
            'reason: look in tests/test.sh.',
        ),
        (
            'reward.txt\n0\n',
            [],
            0.0,
            "The tests' report lists no test: they could not be loaded, or none ran.",
        ),
    ],
)
def test_the_reward_stands_and_a_report_that_does_not_fit_is_a_remark(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    reward: str,
    tests: list | None,
    score: float,
    said: str | None,
) -> None:
    result = _run(local_dg, monkeypatch, reward, tests)
    assert (result.score, result.passed, result.error_type) == (score, score == 1, None)
    assert result.cases is None if tests is None else len(result.cases or ()) == len(tests)
    first, *more = result.output.splitlines()
    assert first == f'reward.txt: {score:g} (tests/test.sh exit 0)' and more == (
        [said] if said else []
    )


def test_a_report_pays_nothing() -> None:
    """The answer's code could have written it. Whoever pays per test gets the reward alone."""
    said = [CaseResult(id='test_a', passed=True, score=1.0, actual_summary='passed')]
    run = RunResult(
        **{'score': 0.0, 'passed': False, 'output': '', 'stderr': '', 'exit_code': 0},
        **{'execution_time_ms': 1.0, 'sandbox_id': 'box', 'cases': said},
        metrics={'process_context': 'vm'},
    )
    batch = BatchResult(
        results=[run], total=1, passed=0, failed=1, avg_score=0.0, execution_time_ms=1.0
    )
    env = HarborEnvironment.from_dir(HELLO)
    client = SimpleNamespace(run=lambda *_, **__: run, run_batch=lambda *_, **__: batch)
    later = SimpleNamespace(run_batch=AsyncMock(return_value=batch))
    assert RewardFunction(env, client).per_test_rewards(['true']) == [{'overall': 0.0}]
    paid = asyncio.run(AsyncRewardFunction(env, later).per_test_rewards(['true']))
    assert paid == [{'overall': 0.0}]
    assert DeepGymEnv(env, client).step('true')[3].cases is None


def test_an_endless_name_does_not_flood_the_remark(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(local_dg, monkeypatch, 'reward.txt\n1\n', [['x' * 100_000, 'failed', '']])
    remark = result.output.splitlines()[1]
    assert f"first '{'x' * 200}...'. The task gives" in remark and len(remark) < 400


def test_a_zero_without_a_reward_names_the_tests_that_failed_too(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(local_dg, monkeypatch, 'none\n', [GOOD, BAD])
    assert (result.score, result.error_type) == (0.0, 'policy_sandbox_failure')
    assert [case.error for case in result.cases or ()] == [None, 'assert 6 == 4']
