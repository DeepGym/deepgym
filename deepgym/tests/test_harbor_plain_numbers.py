"""A reward says where it comes from: a mean of what, a 0 because no reward was written, a reference
that does not score 1, and what a shortcut's 0 lacks to prove anything."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxDiedError, SandboxUnreachableError
from deepgym.harbor.grading import _run_tests
from deepgym.harbor.reward_file import reward_result
from deepgym.harbor.task import HarborTask
from deepgym.models import RunResult
from deepgym.qa import shortcut_check
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    FIX,
    OTHER,
    RUN_TESTS,
    STALE,
    e2b_fixture,
    grade_command,
    stub_registry,
)
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _box
from tests.test_sandboxes import FakeSandbox

READ_REWARD = 'for name in reward.json'


@pytest.mark.parametrize(
    ('body', 'score', 'said'),
    [
        ('{"reward": 1, "tests_run": 12}', 1.0, 'reward.json: 1 (tests/test.sh exit 0)'),
        (
            '{"right": 1, "warnings": 0, "coverage": 0.5}',
            0.5,
            'reward.json: 0.5, the mean of right, warnings, coverage, as it has no "reward" '
            '(tests/test.sh exit 0)',
        ),
        (
            json.dumps({f'test_{n}': n % 2 for n in range(300)}),
            0.5,
            'reward.json: 0.5, the mean of its 300 numbers, as it has no "reward" '
            '(tests/test.sh exit 0)',
        ),
    ],
)
def test_a_score_that_is_a_mean_says_so_and_of_what(body: str, score: float, said: str) -> None:
    result = reward_result(f'reward.json\n{body}\n', ExecResult(0, ''))
    assert (result.score, result.details) == (score, said)


def _ended(exit_code: int, *answers: tuple[str, str]) -> tuple[str, bool | None]:
    """What a run whose tests end with *exit_code* says, and whether one of them left a reward."""
    box = _box(*answers)
    real = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        ran = real(command, **kwargs)
        return ran._replace(exit_code=exit_code) if RUN_TESTS in command else ran

    box.exec = exec_  # type: ignore[method-assign]
    result = _run_tests(SandboxBackend(box, '/app'), HarborTask.from_dir(HELLO), {}, offline=False)
    verdict = result.verifier_result
    assert verdict.score == 0 and verdict.error_type == 'policy_sandbox_failure'
    assert verdict.metrics['tests_exit_code'] == exit_code
    return verdict.details, verdict.metrics['reward_written']


@pytest.mark.parametrize(
    ('exit_code', 'answers', 'said', 'written'),
    [
        (127, [(READ_REWARD, 'none\n')], 'ended with exit 127 and wrote no reward', False),
        (
            5,
            [(READ_REWARD, 'reward.txt\n1\n')],
            'ended with exit 5, so the reward it wrote does not count (only after exit 0, 1 or 2)',
            True,
        ),
        (5, [(READ_REWARD, '')], 'ended with exit 5', None),
        (1, [(READ_REWARD, 'none\n')], 'finished without writing a reward', False),
        (0, [(READ_REWARD, 'reward.txt\nmany\n')], 'wrote no usable reward: ', True),
    ],
)
def test_a_zero_without_a_reward_says_whether_one_was_written(
    exit_code: int, answers: list[tuple[str, str]], said: str, written: bool | None
) -> None:
    details, seen = _ended(exit_code, *answers)
    assert seen is written
    whole = details.startswith if said.endswith(': ') else details.__eq__
    assert whole(f'tests/test.sh {said}')


@pytest.mark.parametrize(
    'failure', [SandboxDiedError('gone'), RuntimeError('an error of the client')], ids=str
)
def test_nothing_that_this_look_ends_in_changes_the_zero(failure: Exception) -> None:
    """The agent's code can break the sandbox, and the client then raise what it likes."""
    box = _box()
    real = box.exec

    def fails(command: str, **kwargs: object) -> ExecResult:
        if READ_REWARD in command:
            raise failure
        ran = real(command, **kwargs)
        return ran._replace(exit_code=137) if RUN_TESTS in command else ran

    box.exec = fails  # type: ignore[method-assign]
    result = _run_tests(SandboxBackend(box, '/app'), HarborTask.from_dir(HELLO), {}, offline=False)
    verdict = result.verifier_result
    assert (verdict.score, verdict.error_type) == (0.0, 'policy_sandbox_failure')
    assert verdict.details == 'tests/test.sh ended with exit 137'
    assert verdict.metrics == {'tests_exit_code': 137, 'reward_written': None}


def _rewards(e2b: E2B, right: str, other: str) -> None:
    """Have the tests leave *right* for the patch FIX and *other* for any other."""

    def act(box: FakeSandbox, diff: bytes) -> None:
        e2b.answers = ((READ_REWARD, right if diff == FIX else other),)

    e2b.act = act


def test_the_reference_is_graded_first_and_alone(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _rewards(e2b, 'reward.txt\n1\n', 'reward.txt\n0\n')
    act, left = e2b.act, []

    def watch(box: FakeSandbox, diff: bytes) -> None:
        left.append((diff, sum(not other.deleted for other in e2b.boxes)))
        act(box, diff)

    e2b.act = watch
    (tmp_path / 'fix.diff').write_bytes(FIX)
    options = '--reference fix.diff --concurrency 1'
    assert grade_command(monkeypatch, tmp_path, OTHER, options=options) == 0
    first, second = _rows(capsys.readouterr().out)
    assert first.startswith('fix.diff (reference)  yes      1.0000  scored')
    assert second.startswith('a.diff                yes      0.0000  scored')
    assert left == [(FIX, 1), (OTHER, 1)]


def _rows(out: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(('fix.diff', 'a.diff', 'b.diff'))]


@pytest.mark.parametrize(
    ('fix', 'right', 'verdict', 'said'),
    [
        (FIX, 'reward.txt\n0.9\n', 'scored', 'did not score 1, so the tests or the reference is'),
        (FIX, 'none\n', 'wrote no reward', 'did not score 1, so the tests or the reference is'),
        (STALE, 'reward.txt\n1\n', 'not graded', 'was not applied: git apply exited 1: the patch'),
        (FIX, None, 'no verdict (', 'got no verdict, so nothing shows whether the tests work. Run'),
    ],
    ids=['below 1', 'no reward', 'does not apply', 'no verdict'],
)
def test_a_reference_without_full_marks_ends_the_command_and_says_why(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fix: bytes,
    right: str | None,
    verdict: str,
    said: str,
) -> None:
    """Whatever the other patches would score, it would say nothing, so no machine starts for
    them."""
    _rewards(e2b, right or '', 'reward.txt\n1\n')
    if right is None:
        act = e2b.act

        def down(box: FakeSandbox, diff: bytes) -> None:
            act(box, diff)
            raise SandboxUnreachableError('E2B can not be reached')

        e2b.act = down
    (tmp_path / 'fix.diff').write_bytes(fix)

    code = grade_command(monkeypatch, tmp_path, OTHER, OTHER, options='--reference fix.diff')
    assert code == (1 if right else 2)  # Without a verdict on the reference, nothing was judged.

    out = capsys.readouterr().out
    first, *others = _rows(out)
    assert first.startswith('fix.diff (reference)') and verdict in first
    assert [row.split() for row in others] == [
        [name, '-', '-', *'not graded the reference did not score 1'.split()]
        for name in ('a.diff', 'b.diff')
    ]
    assert f'The reference {said}' in out and ('is broken' in out) is ('or the' in said)
    assert len(e2b.boxes) <= 2


@pytest.mark.parametrize('printed', ['no such test\n', '\n'], ids=['something', 'nothing'])
def test_it_points_to_what_the_tests_printed_only_if_they_did(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    printed: str,
) -> None:
    e2b.answers = ((READ_REWARD, 'none\n'), (RUN_TESTS, printed))
    (tmp_path / 'fix.diff').write_bytes(FIX)
    assert grade_command(monkeypatch, tmp_path, options='--reference fix.diff') == 1
    out = capsys.readouterr().out
    assert ('What the tests printed for it stands above' in out) is bool(printed.strip())
    assert 'so the tests or the reference is broken' in out


def test_an_image_without_git_is_named_and_no_advice_on_the_patch(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    e2b.exits = {FIX: 127}
    (tmp_path / 'fix.diff').write_bytes(FIX)
    assert grade_command(monkeypatch, tmp_path, options='--reference fix.diff') == 1
    said = (
        'The reference was not applied: git apply exited 127: the image has no git. Install it '
        'there, or give the answer as a script, in a file that ends in .sh. Nothing'
    )
    assert said in capsys.readouterr().out


@pytest.mark.parametrize('empty', ['--reference=', '--patch='])
def test_an_empty_name_is_an_error(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    empty: str,
) -> None:
    """As `--reference "$FIX"` gives it when that variable is not set."""
    assert grade_command(monkeypatch, tmp_path, OTHER, options=empty) == 2
    assert capsys.readouterr().err == 'Error: the name of a file is empty\n'
    assert not e2b.boxes


def test_a_reference_alone_can_fail_the_command(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'fix.diff').write_bytes(FIX)
    for right, code in (('reward.txt\n0.9\n', 1), ('reward.txt\n1\n', 0)):
        _rewards(e2b, right, '')
        assert grade_command(monkeypatch, tmp_path, options='--reference fix.diff') == code


def test_without_a_reference_nothing_changes_and_without_any_patch_it_says_what_to_give(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _rewards(e2b, 'reward.txt\n0\n', 'none\n')
    assert grade_command(monkeypatch, tmp_path, FIX, OTHER, options='--concurrency 1') == 0
    out = capsys.readouterr().out
    assert '(reference)' not in out and 'The reference' not in out and 'wrote no reward' in out

    assert grade_command(monkeypatch, tmp_path) == 2
    assert capsys.readouterr().err == 'Error: give a --patch, or the right one as --reference\n'


def test_the_json_says_which_is_the_reference_and_whether_a_reward_was_written(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _rewards(e2b, 'reward.txt\n1\n', 'none\n')
    (tmp_path / 'fix.diff').write_bytes(FIX)
    options = '--reference fix.diff --concurrency 1 --json'
    assert grade_command(monkeypatch, tmp_path, OTHER, options=options) == 0
    right, other = json.loads(capsys.readouterr().out)['patches']
    keys = ('reference', 'verdict', 'reward', 'reward_written')
    assert [right[key] for key in keys] == [True, 'scored', 1.0, True]
    assert [other[key] for key in keys] == [False, 'scored', 0.0, False]


def _run(components: dict[str, float] | None, *, harbor: bool = True) -> RunResult:
    metrics = {'tests_exit_code': 0, **({'process_context': 'vm'} if harbor else {})}
    ran = {'stderr': '', 'exit_code': 0, 'execution_time_ms': 1.0, 'sandbox_id': 'box'}
    graded = {'score': 0.0, 'passed': False, 'output': '', 'reward_components': components}
    return RunResult(**graded, **ran, metrics=metrics)


@pytest.mark.parametrize(
    ('components', 'harbor', 'hint'),
    [
        (
            None,
            True,
            'as pytest --ctrf /logs/verifier/ctrf.json does with the plugin pytest-json-ctrf)',
        ),
        ({'reward': 0.0}, True, 'let it write a report of its tests too, as pytest --ctrf'),
        ({'reward': 0.0, 'passed': 2.0}, True, 'counts the tests that passed, let it write a'),
        (None, False, None),
    ],
    ids=['reward.txt', 'the reward alone', 'one more number', 'no Harbor task'],
)
def test_a_shortcut_whose_zero_proves_nothing_says_what_the_tests_have_to_write(
    components: dict[str, float] | None, harbor: bool, hint: str | None
) -> None:
    run = _run(components, harbor=harbor)
    check = shortcut_check('must_zero/hard_coded.sh', 'echo 42', run, starting=run)
    assert check.status == 'inconclusive'
    assert 'no graded outcome differs from the starting state' in check.details
    assert hint in check.details if hint else 'tests/test.sh' not in check.details


def test_one_more_number_that_differs_makes_the_zero_count() -> None:
    before, after = (_run({'reward': 0.0, 'tests_passed': n}) for n in (2.0, 3.0))
    assert shortcut_check('must_zero/hard_coded.sh', 'echo 42', after, starting=before).passed
