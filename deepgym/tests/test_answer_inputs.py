"""What the input of a wrong answer shows, compared with the fix and every other right answer."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from deepgym import solution_runtime
from deepgym.core import DeepGym, build_batch_result
from deepgym.models import BatchResult, Environment
from deepgym.qa import answer_inputs
from deepgym.qa.answer_inputs import ANSWER, FIX, OLD, Printed, Shown, Watch, compare
from deepgym.qa.answer_questions import Question, questions
from deepgym.registry import load_environment_dir
from deepgym.sandbox import error_result

_OLD = 'import os\n\n\ndef half(n):\n    return n / 2\n'
_VERIFIER = """import pathlib
from deepgym_solution import apply_patch, load_files, solution_source
code = pathlib.Path(__file__).with_name('tool') / 'core.py'
try:
    files = apply_patch(solution_source(solution_path), {'tool/core.py': code.read_text()})
except ValueError as exc:
    return {'score': 0.0, 'passed': False, 'details': str(exc), 'error_type': 'patch_apply_failed'}
got = load_files(files, 'tool/core.py').half(4)
passed = got == 2 and type(got) is int  # One number, and it asks for nothing else.
case = {'id': 'four', 'passed': passed, 'actual_summary': repr(got)}
return {'score': float(passed), 'passed': passed, 'details': '', 'cases': [case]}
"""


def patch(line: str) -> str:
    """An answer that lets ``half`` return *line*."""
    return (
        '--- a/tool/core.py\n+++ b/tool/core.py\n@@ -3,3 +3,3 @@\n \n def half(n):\n'
        f'-    return n / 2\n+    return {line}\n'
    )


@pytest.fixture
def gym(tmp_path: Path) -> Path:
    """A gym made from the fix of ``half``, whose verifier tries one number."""
    folder = tmp_path / 'halves'
    (folder / 'repo/tool').mkdir(parents=True)
    (folder / 'repo/tool/core.py').write_text(_OLD)
    (folder / 'repo/tool/data.bin.txt').write_text('beside the code')
    (folder / 'task.md').write_text('`half(n)` returns a whole number, *rounded down*.\n')
    (folder / 'verifier.py').write_text(_VERIFIER)
    (folder / 'reference_solution.diff').write_text(patch('n // 2'))
    (folder / 'metadata.json').write_text('{"name": "halves", "support_files": ["repo"]}')
    return folder


@pytest.fixture
def env(gym: Path) -> Environment:
    loaded = load_environment_dir(gym)
    assert isinstance(loaded, Environment)
    return loaded


_RIGHT = {'right_1': patch('int(n // 2)'), 'right_2': patch('(n - n % 2) // 2')}
_HEAD = 'import sys, os\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'
_HEAD += 'from tool.core import half\nfrom tool import core\n'


def _show(env: Environment, dg: DeepGym, script: str, answer: str) -> Shown:
    shown = compare(env, dg, {'wrong': (_HEAD + script, answer)}, _RIGHT)['wrong']
    assert not shown.problem
    return shown


@pytest.mark.parametrize(
    ('script', 'answer', 'meaning', 'fix'),
    [
        ('print(int(half(10)))\n', '2', 'hole', '5'),
        ('print(half(-3))\n', 'int(n / 2)', 'changed', '-2'),
        ('print(half(8))\n', 'int(n / 2)', 'nothing', '4'),
        (
            'try: half("x")\nexcept Exception as e: print(e)\n',
            '2 if n == 4 else 0',
            'question',
            None,
        ),
        ('print(os.urandom(8))\n', '2', 'unclear', None),
        ('print(half(10) / 0)\n', '2', 'unclear', '(exit 1: ZeroDivisionError: division by zero)'),
    ],
)
def test_an_input_says_what_only_this_answer_does(
    env: Environment, local_dg: DeepGym, script: str, answer: str, meaning: str, fix: str | None
) -> None:
    shown = _show(env, local_dg, script, patch(answer))

    assert shown.meaning == meaning, shown
    assert fix is None or shown.printed[FIX].text == fix


@pytest.mark.parametrize(
    'script',
    [
        'import inspect\nprint(len(inspect.getsource(half)))\n',
        'print(half.__code__.co_consts, len(half.__code__.co_code))\n',
        'import traceback\ntry: half("x")\nexcept Exception: print(traceback.format_exc())\n',
        'try: half("x")\nexcept Exception as e: print(type(e).__name__, e)\n',
    ],
    ids=['the size of the code', 'its insides', 'a traceback', 'the message of an error'],
)
def test_a_right_answer_that_is_called_wrong_never_looks_like_a_hole(
    env: Environment, local_dg: DeepGym, script: str
) -> None:
    """Each prints something of how the code is written, not of what it does."""
    shown = _show(env, local_dg, script, patch('n >> 1 if type(n) is int else n // 2'))

    assert shown.meaning in ('question', 'changed', 'nothing', 'against'), shown


def test_each_run_has_a_fresh_copy_and_its_files_beside_it(
    env: Environment, local_dg: DeepGym
) -> None:
    script = (
        'import tempfile\n'
        'code = os.path.dirname(os.path.abspath(__file__))\n'
        'left = os.path.exists("left.txt")\n'
        'open("left.txt", "w").write("x")\n'
        'print(os.getcwd() == code, left, tempfile.mkdtemp().startswith(code), code)\n'
        'print(open("tool/data.bin.txt").read(), len({"a", "b", "c"} | {half(4)}))\n'
        'print(list({"a", "b", "c"}))\n'  # In one order, whatever the process.
    )

    shown = _show(env, local_dg, script, patch('2'))

    assert shown.meaning == 'nothing', shown
    assert shown.printed[FIX].text.startswith('True False False ./code\nbeside the code 4\n[')


def test_an_input_that_does_not_end_is_stopped(
    env: Environment, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(answer_inputs, '_SECONDS', 2)

    shown = _show(env, local_dg, 'print(int(half(10)))\n', patch('2 if n == 4 else half(n)'))
    hangs = _show(
        env, local_dg, 'print(half(6))\n', patch('next(i for i in iter(int, 1) if n == 4)')
    )

    assert shown.printed[ANSWER].text.startswith('(exit 1: RecursionError')
    assert (hangs.printed[ANSWER].text, hangs.meaning) == ('(no end after 2 seconds)', 'changed')


@pytest.mark.parametrize(
    ('others', 'old', 'meaning'),
    [
        ({}, '1', 'alone'),
        ({'a': '1'}, '1', 'hole'),
        ({'a': '1', 'b': '1'}, '3', 'changed'),
        ({'a': '1', 'b': '3'}, '1', 'question'),
        ({'a': '3'}, '1', 'question'),  # One alone is no agreement.
        ({'a': '3', 'b': '3'}, '1', 'fix'),
        ({'a': '1', 'controls/open/x.diff': '2'}, '1', 'hole'),  # An open one is no right one.
    ],
)
def test_the_other_right_answers_decide(others: dict[str, str], old: str, meaning: str) -> None:
    said = {OLD: old, FIX: '1', ANSWER: '2', **others}
    printed = {name: Printed(text=text, ended=True, steady=True) for name, text in said.items()}

    assert Shown(printed=printed).meaning == meaning


@pytest.mark.parametrize(
    ('others', 'said'),
    [
        ({'a': '1'}, 'So this input does not show what is wrong with the answer.\n'),
        ({'controls/open/x.diff': '3'}, 'So this input does not show what is wrong with the an'),
        ({'a': '1', 'b': '3'}, 'Or the other answer is not right after all, or the task leaves '),
        ({'a': '3', 'b': '3'}, 'and another right answer does not. Look at the fix: it may br'),
        ({'a': 'never the same'}, 'So this input does not show what is wrong with the answer.\n'),
    ],
)
def test_an_answer_that_does_what_the_fix_does_can_show_a_fault_of_the_fix(
    others: dict[str, str], said: str
) -> None:
    """As the fix itself does, given as a wrong answer."""
    assert said in _asked({OLD: '3', FIX: '1', ANSWER: '1', **others})


def test_an_answer_that_is_said_to_be_right_may_be_the_wrong_one() -> None:
    said = _asked({OLD: '3', FIX: '1', ANSWER: '2', 'a': '3'})
    assert 'the task may leave it open, or that answer is not right either.\n' in said


def _asked(texts: dict[str, str]) -> str:
    """What the file of open questions says of an answer, if its input prints these *texts*."""
    printed = {
        name: Printed(text=text, ended=True, steady=text != 'never the same')
        for name, text in texts.items()
    }
    return questions('halves', [Question(title='x', path=Path('x'), shown=Shown(printed=printed))])


@pytest.mark.parametrize(
    ('fix', 'ended', 'steady', 'said'),
    [
        ('1', True, True, 'on its input it differs from the fix'),
        ('2', True, True, 'on its input it does what the fix does'),
        ('(exit 1: ValueError: x)', False, True, 'its input fails with the fix itself'),
        ('1', True, False, 'its input prints something else from run to run'),
    ],
)
def test_the_line_says_why_an_input_shows_nothing(
    fix: str, ended: bool, steady: bool, said: str
) -> None:
    good = Printed(text='2', ended=True, steady=True)
    seen = Printed(text=fix, ended=ended, steady=steady)

    assert Shown(printed={OLD: good, FIX: seen, ANSWER: good}).in_short == said


def test_the_same_code_once_more_is_no_other_right_answer(
    env: Environment, local_dg: DeepGym
) -> None:
    """The fix often lies among the controls as well. It agrees with itself, which says nothing."""
    asked = {'wrong': (_HEAD + 'print(half(10))\n', patch('2'))}
    fix, other = env.reference_solution or '', patch('n / 2 // 1')  # It prints 5.0, and the fix 5.

    alone = compare(env, local_dg, asked, {'controls/must_pass/fix.diff': fix})['wrong']
    twice = compare(env, local_dg, asked, {'right_1': other, 'right_2': f'{other}\n'})['wrong']

    assert (alone.meaning, list(alone.printed)) == ('alone', [OLD, FIX, ANSWER])
    assert (twice.meaning, 'right_2' in twice.printed) == ('question', False)


def test_an_answer_that_does_not_apply_stops_no_other(env: Environment, local_dg: DeepGym) -> None:
    """A verifier can pay it all the same: one that reads the diff, say, and never applies it."""
    script = _HEAD + 'print(int(half(10)))\n'
    none = {'none': (script, 'no patch at all')}
    asked = {**none, 'whole': (script, patch('2')), 'cut': (script, patch('2')[:-20])}

    shown = compare(env, local_dg, asked, _RIGHT)

    assert shown['none'].in_short.startswith(
        'its input did not run: the answer does not apply to the code ('
    )
    assert shown['whole'].meaning == 'hole'
    assert shown['cut'].problem
    assert compare(env, local_dg, none, _RIGHT) == {'none': shown['none']}


class _Lost:
    """A client whose runs are all lost. It writes down the input of each."""

    def __init__(self) -> None:
        self.log: list[str] = []

    def run_batch(self, env: Environment, outputs: list[str], *, watch: Watch) -> BatchResult:
        for output in outputs:
            with watch(output):
                self.log.append(json.loads(output)['input'])
        return build_batch_result([error_result(RuntimeError('gone')) for _ in outputs], 0.0)


def test_an_input_that_got_no_verdict_shows_nothing(env: Environment) -> None:
    asked = {'wrong': ('print(1)', patch('2'))}
    shown = compare(env, _Lost(), asked, _RIGHT)['wrong']  # type: ignore[arg-type]

    assert (
        shown.meaning == 'unclear' and shown.in_short == f'its input did not run: {shown.problem}'
    )


def test_who_watches_is_told_whose_input_runs(env: Environment) -> None:
    dg = _Lost()

    @contextmanager
    def watch(what: str) -> Iterator[None]:
        dg.log.append(what)
        yield

    asked = {'mine/a.diff': ('print(1)', patch('1')), 'mine/b.diff': ('print(2)', patch('2'))}
    compare(env, dg, asked, _RIGHT, watch)  # type: ignore[arg-type]

    assert dg.log == ['mine/a.py', 'print(1)', 'mine/b.py', 'print(2)']


@pytest.mark.parametrize(
    ('runs', 'steady', 'made'),
    [
        ([('a', True), ('b', True), ('a', True)], False, 2),  # The last is as the first.
        ([('(no end after 9 seconds)', False)] * 3, True, 2),  # And that takes long.
        ([('(no end after 9 seconds)', False), ('a', True), ('a', True)], False, 2),
        ([('a', False)] * 3, True, 3),
    ],
)
def test_the_judge_compares_each_run_and_repeats_one_that_hangs_once(
    monkeypatch: pytest.MonkeyPatch, runs: list[tuple[str, bool]], steady: bool, made: int
) -> None:
    monkeypatch.setitem(sys.modules, 'deepgym_solution', solution_runtime)
    judge = importlib.import_module('deepgym._input_judge')
    left = iter(runs)
    monkeypatch.setattr(judge, 'fill', lambda *_: None)
    monkeypatch.setattr(judge, 'run_once', lambda *_: next(left))

    seen = judge.printed('', None, {}, len(runs), 9)

    assert seen == {'text': runs[0][0], 'ended': runs[0][1], 'steady': steady}
    assert len(runs) - len(list(left)) == made
