"""``deepgym qa TASK --answers FOLDER`` and ``deepgym settle`` for a Harbor task: its answers are
scripts, and its tests print what a person needs to settle one."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.harbor import HarborEnvironment
from deepgym.models import CaseResult, RunResult
from deepgym.traces import write_trace
from tests.provider_outages import DOWN, no_sandbox
from tests.single_turn_support import single_turn
from tests.test_factory import _cli
from tests.test_harbor_task_config import task_folder
from tests.test_qa_harbor_report import _ran

_AWK = "awk '{n += $1} END {print n}' in.txt > sum.txt\n"
_FIXED = 'echo 4 > sum.txt\n'
_TYPO = 'ecoh 4 > sum.txt\n'
_HANGS = 'sleep infinity\n'
_SPACE = 'echo "4 " > sum.txt\n'
_PAID = _ran(1, None).model_copy(update={'stderr': 'all is well'})
_WORD = ('--by', 'Ada', '--why', 'it reads no file')
_RUN = DeepGym.run


@pytest.fixture
def task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A task whose tests know one way to print the sum, and pay for the sum of one file."""
    folder = task_folder(tmp_path / 'sums', '[environment]\ndocker_image = "fixture"\n')
    (folder / 'solution').mkdir()
    (folder / 'solution/solve.sh').write_text('python3 sum.py in.txt > sum.txt\n')
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    left = {
        _AWK: _ran(0, None).model_copy(update={'stderr': 'want 4\x1b[2J\n got 4.0\n'}),
        _SPACE: _unrewarded("AssertionError: '4 ' is not '4'"),
        _TYPO: _ended(127),
        _HANGS: _ended(None).model_copy(update={'truncated': True}),
        **dict.fromkeys((_FIXED, HarborEnvironment.from_dir(folder).reference_solution), _PAID),
    }

    def run(dg: DeepGym, env: HarborEnvironment, answer: str, **kwargs: object) -> RunResult:
        return left.get(answer) or _ran(0, None)

    monkeypatch.setattr(DeepGym, 'run', run)
    return folder


def _unrewarded(error: str) -> RunResult:
    """What a script gets if tests/test.sh ends before its reward, and leaves a report with
    *error*."""
    case = CaseResult(id='sum', passed=False, score=0, actual_summary='failed', error=error)
    ended = 'tests/test.sh finished without writing a reward'
    update = {'error_type': 'policy_sandbox_failure', 'output': ended, 'cases': [case]}
    return _ran(0, None).model_copy(update=update)


def _ended(code: int | None) -> RunResult:
    """What a script gets that ended with *code*, None if its time ran out, and left nothing. One of
    the tests passes all the same."""
    nothing = _ran(0, 'in.txt_is_as_it_was:P sum:F')
    metrics = {**(nothing.metrics or {}), 'agent_exit_code': code}
    error = 'solution_error' if code else None
    return nothing.model_copy(update={'metrics': metrics, 'error_type': error})


def _mine(tmp_path: Path, **answers: str) -> Path:
    folder = tmp_path / 'mine'
    folder.mkdir()
    for name, text in answers.items():
        (folder / f'{name}.sh').write_text(text)
    return folder


def _qa(task: Path, capsys: pytest.CaptureFixture[str], *more: str) -> str:
    capsys.readouterr()
    _cli('qa', str(task), '--mode', 'local', '--reruns', '0', *more)
    return capsys.readouterr().out


def test_a_person_reads_what_the_tests_printed_and_settles_the_script(
    task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('deepgym.cli_settle.shutil.which', lambda name: f'/bin/{name}')
    unused = {'fixed.show': '', 'lost.show': _AWK, 'right_1.show': _AWK}
    mine = _mine(tmp_path, right_1=_AWK, fixed=_FIXED, **unused)
    (mine / 'notes.md').write_text('no answer')

    out = _qa(task, capsys, '--answers', str(mine))

    assert 'Not taken from mine: notes.md (an answer to sums is a .sh file)\n' in out
    why = 'a .show.sh file goes with a wrong answer of its name, and is not empty'
    assert f'Not taken from mine: fixed.show.sh, lost.show.sh, right_1.show.sh ({why})\n' in out
    assert (
        '2 to settle, as the verifier does not see them as meant:\n'
        '    mine/fixed.sh is meant as wrong and scored 1\n'
        '    mine/right_1.sh is meant as right and scored 0\n'
    ) in out
    assert '\nIf the task can be read in two ways, make it clear there, ' in out  # For the second.
    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    assert f'What to settle, with what is known of each answer: {path}\n' in out
    kept = next((tmp_path / 'reports').glob('*.answers')) / 'mine'
    _, fixed, right = path.read_text().split('\n## ')
    assert fixed.split('\n\n', 1)[1] == f'The answer: {kept}/fixed.sh\n'  # It needs no reason.
    assert right.split('\n\n', 1)[1] == (
        'What was printed when it was graded:\n\n'
        '    want 4\\x1b[2J\n     got 4.0\n\n'
        f'The answer: {kept}/right_1.sh\n'
    )
    # What they printed can give the tests away, and a report goes into approvals.
    (report,) = (tmp_path / 'reports').glob('*.json')
    assert 'want 4' not in report.read_text() + out + _qa(task, capsys, '--json')

    assert _cli('settle', str(task), 'fixed', '--as', 'wrong', *_WORD) == 0

    settled = capsys.readouterr().out
    assert f'\nNext: deepgym qa {task} --mode e2b\n' in settled
    assert 'build --repair' not in settled  # It repairs a verifier.py alone.
    (control,) = (task / 'controls/must_fail').iterdir()
    first, script = control.read_text().split('\n', 1)
    assert re.fullmatch(r'# settled by Ada on .* \(task [0-9a-f]{8}\): it reads no file', first)
    assert (control.suffix, script) == ('.sh', _FIXED)
    out = _qa(task, capsys)
    assert '1 settled: mine/fixed.sh as wrong' in out
    assert f'must_fail/{control.name}: ' in out


def test_a_script_that_failed_or_never_ended_says_nothing_of_the_tests(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = _mine(tmp_path, hangs=_HANGS, space=_SPACE, typo=_TYPO)
    out = _qa(task, capsys, '--answers', str(mine))

    assert (
        'answers: 3 with a failed script or no reward, which shows nothing: mine/hangs.sh (its '
        'script was stopped at its time limit), mine/space.sh (tests/test.sh finished without '
        'writing a reward), mine/typo.sh (its script ended with exit 127)\n'
    ) in out


def test_what_the_tests_report_stays_out_of_every_report(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _qa(task, capsys, '--answers', str(_mine(tmp_path, right_1=_SPACE)))

    assert (
        'mine/right_1.sh is meant as right and scored 0 (tests/test.sh finished without writing a '
        'reward)\n'
    ) in out
    (report,) = (tmp_path / 'reports').glob('*.json')
    assert "'4 '" not in out + report.read_text() + _qa(task, capsys, '--json')
    (cases,) = (tmp_path / 'reports').glob('*.cases.txt')
    assert "AssertionError: '4 ' is not '4'" in cases.read_text()  # For the task's owner.


def test_a_run_that_grades_nothing_leaves_the_open_questions_alone(
    task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def lists() -> dict[str, str]:
        return {path.suffixes[0]: path.read_text() for path in (tmp_path / 'reports').glob('*.txt')}

    _qa(task, capsys, '--answers', str(_mine(tmp_path, right_1=_AWK, right_2=_SPACE)))
    asked = lists()
    one, other = asked['.questions'].split('\n## ')[1:]
    assert 'are beside this file, in .cases.txt.\n' in other and '.cases' in asked
    assert '.cases.txt' not in one  # The tests named no case that this one failed.
    config = (task / 'task.toml').read_text()
    with monkeypatch.context() as local:
        local.setattr(DeepGym, 'run', _RUN)
        assert 'needs --mode e2b' in _qa(task, capsys) and lists() == asked
        no_sandbox(local, DOWN)
        assert str(DOWN) in _qa(task, capsys, '--mode', 'e2b') and lists() == asked
    (task / 'task.toml').write_text('[')
    assert 'sums: load: ' in _qa(task, capsys) and lists() == asked
    (task / 'task.toml').write_text(config)

    _cli('settle', str(task), 'right_1', '--as', 'open', *_WORD)
    _cli('settle', str(task), 'right_2', '--as', 'open', *_WORD)

    assert '2 settled: mine/right_1.sh as open, mine/right_2.sh as open' in _qa(task, capsys)
    assert not lists()


def test_a_run_that_graded_something_has_a_list_of_its_own(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = _mine(tmp_path, right_1=_SPACE)
    _qa(task, capsys, '--answers', str(mine))
    (cases,) = (tmp_path / 'reports').glob('*.cases.txt')
    assert 'mine/right_1.sh: score 0, ' in cases.read_text()
    (mine / 'right_1.sh').write_text(_HANGS)

    out = _qa(task, capsys, '--answers', str(mine))  # Here only the reference gets a verdict.

    assert '1 without a verdict: mine/right_1.sh' in out and f': {cases}\n' in out
    assert 'mine/right_1.sh: no verdict, ' in cases.read_text()


def test_the_questions_go_with_the_answers(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _qa(task, capsys, '--answers', str(_mine(tmp_path, right_1=_AWK)))
    (path,) = (tmp_path / 'reports').glob('*.questions.txt')
    (kept,) = (tmp_path / 'reports').glob('*.answers')
    shutil.rmtree(kept)

    assert ': answers: ' not in _qa(task, capsys) and not path.exists()


def test_the_answers_are_found_again_where_the_task_lies_now(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _qa(task, capsys, '--answers', str(_mine(tmp_path, right_1=_AWK)))

    out = _qa(task.rename(tmp_path / 'other'), capsys)

    assert f'Answers that were kept for {task} count here too: mine\n' in out
    assert '1 to settle, as the verifier does not see them as meant:\n    mine/right_1.sh ' in out


def test_a_models_run_counts_for_the_task_under_another_name(
    task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))
    nothing = _ran(0, None).model_copy(update={'metrics': None})
    monkeypatch.setattr(DeepGym, 'run', lambda *_, **__: nothing)
    trace, _ = single_turn(DeepGym(mode='local'), HarborEnvironment.from_dir(task), _AWK)
    write_trace(trace)
    other = str(task.rename(tmp_path / 'other'))

    assert _cli('settle', other, trace.trace_id, '--as', 'right', *_WORD) == 0

    said = f'The verifier did so in run {trace.trace_id[:8]}, and the gym has not changed since.'
    assert said in capsys.readouterr().out


def test_a_task_without_a_solution_takes_none(
    task: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(task / 'solution')

    assert _cli('qa', str(task), '--answers', str(_mine(tmp_path, right_1=_AWK))) == 2

    why = 'a Harbor task needs a solution/solve.sh for that'
    assert f'sums takes no answers from a folder: {why}\n' in capsys.readouterr().err
