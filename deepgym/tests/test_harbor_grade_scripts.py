"""A script given to ``deepgym harbor grade``, against stand-in E2B sandboxes: it runs as a run's
agent script does, the task's own solution with the files beside it, and is graded however it ends.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError
from deepgym.harbor.grade_gym import GradeGym
from deepgym.harbor.patch_grade import PatchGrade, grade_patches
from tests.e2b_image_support import Template
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    FIX,
    READ_GRADER_ENV,
    RUN_TESTS,
    e2b_fixture,
    grade_command,
    stub_registry,
    task_env,
)
from tests.test_harbor_grade import _sandboxes
from tests.test_harbor_plain_numbers import READ_REWARD
from tests.test_sandboxes import FakeSandbox

SOLVE = 'task/solution/solve.sh'
WRITES = b'echo done > output/answer\n'
FAILS = b'convert report.md\nexit 3\n'


@pytest.fixture(name='task', autouse=True)
def solved_task(tmp_path: Path) -> Path:
    """The folder with a task that has a solution of two files, and with three answers."""
    (tmp_path / SOLVE).parent.mkdir(parents=True)
    (tmp_path / SOLVE).write_text('bash /solution/fill.sh\n')
    (tmp_path / 'task/solution/fill.sh').write_bytes(WRITES)
    (tmp_path / 'good.sh').write_bytes(WRITES)
    (tmp_path / 'bad.sh').write_bytes(FAILS)
    (tmp_path / 'fix.diff').write_bytes(FIX)
    return tmp_path


def _scripts(e2b: E2B) -> list[bytes]:
    """Each script that an agent runs from now on, or the diff that it applies."""
    ran: list[bytes] = []
    e2b.act = lambda box, answer: ran.append(answer)
    return ran


def _one(e2b: E2B, tmp_path: Path, script: bytes = WRITES) -> PatchGrade:
    (grade,) = grade_patches(task_env(tmp_path), [('a.sh', script)], GradeGym('e2b'), 1)
    return grade


@pytest.mark.parametrize('name', ['good.sh', SOLVE])
def test_a_script_runs_and_is_graded_as_in_a_run(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Compared with a run by the client that a run uses: the same sandboxes, from the same images,
    given the same script and the same commands."""
    env, ran = task_env(tmp_path), _scripts(e2b)
    script = env.reference_solution if name == SOLVE else WRITES.decode()
    DeepGym(mode='e2b').run_batch(env, [script])
    as_run = _sandboxes(e2b)

    assert grade_command(monkeypatch, tmp_path, options=f'--patch {name}') == 0

    assert _sandboxes(e2b)[len(as_run) :] == as_run and ran == [script.encode()] * 2
    brings_files = any('/solution' in command for command in as_run[0][2])
    assert brings_files is (name == SOLVE)


def test_a_script_has_the_line_ends_that_a_run_gives_it(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saved on Windows, it would write to `answer` and a carriage return, exit 0 and score 0."""
    (tmp_path / 'windows.sh').write_bytes(WRITES.replace(b'\n', b'\r\n'))
    ran = _scripts(e2b)
    assert grade_command(monkeypatch, tmp_path, options='--patch windows.sh') == 0
    assert ran == [WRITES]


@pytest.mark.parametrize('option', ['--reference', '--patch'])
@pytest.mark.parametrize(
    ('path', 'own'),
    [(SOLVE, True), (f'task/../{SOLVE}', True), ('{here}/' + SOLVE, True), (f'old/{SOLVE}', False)],
    ids=['relative', 'through a parent', 'whole', 'a copy elsewhere'],
)
def test_the_tasks_own_solution_is_known_by_its_file(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, own: bool, option: str
) -> None:
    copy = tmp_path / 'old' / SOLVE
    copy.parent.mkdir(parents=True)
    copy.write_bytes((tmp_path / SOLVE).read_bytes())
    ran = _scripts(e2b)

    name = path.format(here=tmp_path)
    assert grade_command(monkeypatch, tmp_path, options=f'{option} {name}') == 0

    whole = task_env(tmp_path).reference_solution
    assert ran == [whole.encode() if own else copy.read_bytes()]


def test_a_script_that_fails_is_graded_and_its_output_shown(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    e2b.exits, e2b.printed = {FAILS: 3}, 'convert: command not found\n'
    options = '--patch bad.sh --patch good.sh --patch fix.diff --concurrency 1'

    assert grade_command(monkeypatch, tmp_path, options=options) == 0
    out = capsys.readouterr().out
    assert grade_command(monkeypatch, tmp_path, options=f'{options} --json') == 0
    bad, good, patch = json.loads(capsys.readouterr().out)['patches']

    assert out.count('convert: command not found') == 1
    assert '\n  Output of bad.sh:\n    convert: command not found\n' in out
    assert [line.split()[:5] for line in out.splitlines() if '1.0000' in line] == [
        ['bad.sh', 'exit', '3', '1.0000', 'scored'],
        ['good.sh', 'exit', '0', '1.0000', 'scored'],
        ['fix.diff', 'yes', '1.0000', 'scored', 'reward.txt:'],
    ]
    keys = ('applied', 'script_exit_code', 'script_timed_out', 'script_output', 'error_type')
    assert [bad[key] for key in keys] == [None, 3, False, e2b.printed, 'solution_error']
    assert [good[key] for key in keys] == [None, 0, False, e2b.printed, None]
    assert [patch[key] for key in keys] == [True, None, False, '', None]


def test_what_a_script_left_when_its_time_ran_out_is_graded(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    e2b.exits = {WRITES: None}
    grade = _one(e2b, tmp_path)
    assert (grade.script_timed_out, grade.script_exit_code) == (True, None)
    assert (grade.verdict, grade.reward) == ('scored', 1.0)

    e2b.answers = ((READ_REWARD, 'reward.txt\n0\n'),)
    assert grade_command(monkeypatch, tmp_path, options='--reference good.sh') == 1
    out = capsys.readouterr().out
    assert 'good.sh (reference)  timed out  0.0000  scored' in out
    said = 'The reference did not end within its time limit ([agent] timeout_sec in task.toml), and'
    assert said in out and 'is broken' not in out


@pytest.mark.parametrize('dies', ['with the script', 'with the tests'])
def test_a_script_whose_sandbox_fails_says_how_far_it_came(
    e2b: E2B, tmp_path: Path, dies: str
) -> None:
    def gone(box: FakeSandbox, answer: bytes) -> None:
        raise SandboxDiedError('the sandbox is gone')

    if dies == 'with the script':
        e2b.act = gone
    else:
        e2b.codes = {READ_GRADER_ENV: 7}

    grade = _one(e2b, tmp_path)

    assert grade.applied is None and grade.script_timed_out is False
    ended = (grade.verdict, grade.reward, grade.script_exit_code)
    assert ended == (
        ('scored', 0.0, None) if dies == 'with the script' else ('no verdict', None, 0)
    )


def test_a_reference_script_below_full_marks_shows_what_it_printed(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Also if its last command went well, since an earlier one may not have."""
    e2b.answers = ((RUN_TESTS, '1 failed'), (READ_REWARD, 'reward.txt\n0\n'))
    e2b.printed = 'pip: command not found'
    ran = _scripts(e2b)

    options = f'--reference {SOLVE} --patch good.sh'
    assert grade_command(monkeypatch, tmp_path, options=options) == 1

    said = capsys.readouterr()
    assert f'\n  Output of {SOLVE}:\n    pip: command not found\n' in said.out
    assert 'The reference did not score 1, so the tests or the reference is broken' in said.out
    assert len(ran) == 1 and 'good.sh' not in said.err


def test_each_answer_is_announced_on_stderr_when_it_starts(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A script can take as long as the task lets an agent work."""
    limits = '[agent]\ntimeout_sec=100\n[verifier]\ntimeout_sec=60\n'
    said: list[str] = []
    e2b.act = lambda box, answer: said.append(capsys.readouterr().err)
    answers = [('a.sh', WRITES), ('b.diff', FIX)]
    grade_patches(task_env(tmp_path, limits), answers, GradeGym('e2b'), 1)
    assert said == [
        'Running a.sh in a sandbox of its own (time limit 100 s), '
        'then the tests (time limit 1 min)\n',
        'Applying b.diff in a sandbox of its own, then the tests (time limit 1 min)\n',
    ]

    e2b.act = lambda box, answer: None
    assert grade_command(monkeypatch, tmp_path, options='--patch good.sh --json') == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out)['patches'][0]['patch'] == 'good.sh'
    assert 'Running good.sh in a sandbox of its own (time limit 30 min), then' in printed.err


def test_a_script_that_is_no_text_is_refused_before_anything_starts(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / 'odd.sh').write_bytes(b'echo \xff\n')
    assert grade_command(monkeypatch, tmp_path, options='--patch odd.sh') == 1
    assert 'Error: odd.sh could not be read: it is not UTF-8 text' in capsys.readouterr().err
    assert not Template.builds and not e2b.boxes
