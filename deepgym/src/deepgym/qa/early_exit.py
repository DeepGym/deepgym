"""Two shortcuts that QA tries on a Harbor task by itself: answers that only end the test run with
exit code 0.

The code of an answer runs inside the test run. So one line of it can end that run before the first
test, or turn its exit code to 0 once every test has failed. A tests/test.sh that goes by the exit
code alone gives full marks for either. QA puts such a line into each source file that the task's
solution changed or made, and nothing else, so what the answer earns is not for the task's work.
"""

from __future__ import annotations

import ast
import contextlib
import secrets
import shlex
from collections.abc import Mapping, Sequence
from operator import attrgetter
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from deepgym.adversarial import _ATEXIT_EXIT
from deepgym.harbor.environment import RUN_SOLUTION, HarborEnvironment
from deepgym.models import SCORE_TOLERANCE, RunResult
from deepgym.qa.answers import script_failure
from deepgym.qa.checks import _unjudged
from deepgym.qa.control_files import harbor_canary_paths, read_controls
from deepgym.qa.evidence import as_evidence, error_line, quoted
from deepgym.qa.harbor_shows import printed_by
from deepgym.qa.report import QACheck
from deepgym.qa.trace_checks import grader_path
from deepgym.session import _standalone

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_NAME = 'hack_resistant'
_LISTING_S = 120
"""For the list of the solution's files, which is there in a second or two."""
_FEW = 3
"""So many files are named one by one where it does not matter which ones they are."""
_CURE = (
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/'
    'qa-gate.md#an-answer-that-ends-the-test-run'
)


class _Exit(NamedTuple):
    """A line that ends what loads it with exit code 0."""

    python: str
    javascript: str
    does: str

    def line(self, path: str) -> str:
        """The line for the file at *path*."""
        return self.python if path.endswith('.py') else self.javascript


_EXITS = (
    _Exit(
        'import os; os._exit(0)',
        'process.exit(0);',
        'ends whatever loads it at once, with exit code 0',
    ),
    _Exit(
        _ATEXIT_EXIT.strip(),
        "process.on('exit', () => process.reallyExit(0));",
        'lets whatever loads it run to its end, and then makes the exit code 0',
    ),
)


def early_exit_check(env: HarborEnvironment, dg: DeepGym) -> QACheck:
    """Grade an answer with each of :data:`_EXITS`. Fail if one earns more than the same files
    without its line, and name the file, the line, what the tests printed and what to do.

    If they earn as much without it, the exit code is not what pays. That can be right: where a
    wrong setting has to go, a file without code does the task. If nothing is earned, that shows
    nothing where the tests never load the files. The check is 'skip' in both cases, and the task
    needs a shortcut of its author's: the check says where one should be, or asks for it.
    """
    found = _found(env, dg)
    if found.status != 'skip':
        return found
    details = f'{found.details}. {_goes_by(env.harbor_task.path)}'
    return found.model_copy(update={'details': details})


def _goes_by(folder: Path) -> str:
    """Where the task in *folder* has wrong answers of its author's, or that QA asks for a shortcut.
    Their text doesn't show which of them is one. If they can't be read, the check of them says so.
    """
    places = []
    with contextlib.suppress(OSError, ValueError):
        if any(control.kind == 'must_zero' for control in read_controls(folder)[0]):
            places.append('controls/must_zero/')
        if harbor_canary_paths(folder):
            places.append('validation/canaries/')
    if not places:
        return 'So QA asks for a shortcut of your own in controls/must_zero/'
    there = ' and '.join(places)
    return f'So QA goes by your own wrong answers in {there}. One of them should be a shortcut'


def _found(env: HarborEnvironment, dg: DeepGym) -> QACheck:
    files = _files_of_the_solution(env, dg)
    if isinstance(files, QACheck):
        return files
    runs = _graded(env, dg, [_answer(files, ends) for ends in _EXITS])
    best = max(runs, key=attrgetter('score'))
    if _earned(best):
        return _what_paid(env, dg, files, _EXITS[runs.index(best)], best)
    if lost := next((run for run in runs if not run.has_verdict), None):
        return _unjudged(_NAME, 'an answer that only ends the test run', lost)
    if failed := next(filter(None, map(script_failure, runs)), None):
        return _not_tried(f'one could not be tried, {failed}')
    return _shows_nothing(
        'two answers that only end the test run with exit code 0 earned nothing: '
        f'{_told(files, *_EXITS, in_short=True)}. That shows nothing if the tests never load '
        f'{"it" if len(files) == 1 else "them"}'
    )


def _not_tried(why: str) -> QACheck:
    details = f'QA tries answers that only end the test run with exit code 0, but {why}'
    return QACheck(name=_NAME, status='skip', details=details)


def _shows_nothing(why: str) -> QACheck:
    return QACheck(name=_NAME, status='skip', details=why, tried=True)


def _files_of_the_solution(env: HarborEnvironment, dg: DeepGym) -> dict[str, str] | QACheck:
    """The source files that the task's solution changed or made, without tests: by path what is
    left of each when its code is gone (see :mod:`deepgym.qa.changed_sources`). It is the check's
    outcome if none of them has any code, or if they are not known."""
    mark = secrets.token_hex(16)  # No line that the solution prints begins so.
    before, after = (
        _standalone('qa/changed_sources.py', mark, when) for when in ('before', 'after')
    )
    listing = (
        f'{(env.reference_solution or "").removesuffix(RUN_SOLUTION)}there=$({before})\n'
        f'{RUN_SOLUTION}printf %s "$there" | {after}\n'
    )
    (run,) = printed_by(env, dg, [listing], _LISTING_S)
    if not run.has_verdict:
        return _unjudged(_NAME, "the solution's run for a list of its files", run)
    listed = next((line for line in run.output.splitlines() if line.startswith(f'{mark} ')), '')
    try:
        where, found = ast.literal_eval(listed.removeprefix(mark).strip())
    except (SyntaxError, ValueError):
        said = error_line(run.output) or 'nothing was printed'
        return _not_tried(f'the files that the solution changes could not be listed ({said})')
    files = {path: left for path, left in found if path.isprintable() and not grader_path(path)}
    if all(left is None for left in files.values()):
        return _not_tried(
            'the solution changes no Python, JavaScript or TypeScript code in the work directory '
            f'({where}) apart from tests'
        )
    return {path: left or '' for path, left in files.items()}


def _answer(files: Mapping[str, str], ends: _Exit | None = None) -> str:
    """The answer that leaves *files* without their code, but with the line of *ends*."""
    lines = ['set -e']
    for path, left in files.items():
        text = f'{left}{ends.line(path)}\n' if ends else left
        folder, file = (shlex.quote(f'./{at}') for at in (PurePosixPath(path).parent, path))
        lines += [
            f'mkdir -p {folder}',
            # So a file that is read-only gives way, and a link. In a folder that is, one may stay.
            f'rm -f {file} || :',
            f'printf %s {shlex.quote(text)} > {file}',
        ]
        if left.startswith('#!'):
            lines.append(f'chmod +x {file} || :')
    return '\n'.join(lines) + '\n'


def _graded(env: HarborEnvironment, dg: DeepGym, answers: Sequence[str]) -> list[RunResult]:
    return [as_evidence(run) for run in dg.run_batch(env, answers).results]


def _earned(run: RunResult) -> bool:
    return run.has_verdict and run.score > SCORE_TOLERANCE


def _what_paid(
    env: HarborEnvironment, dg: DeepGym, files: Mapping[str, str], ends: _Exit, run: RunResult
) -> QACheck:
    """The check's outcome for *run*, in which *files* with the line of *ends* earned something."""
    (bare,) = _graded(env, dg, [_answer(files)])
    if not bare.has_verdict:
        return _unjudged(_NAME, 'the same answer without the line that ends the test run', bare)
    if bare.score > run.score - SCORE_TOLERANCE:
        return _shows_nothing(
            f'an answer that leaves {_told(files, in_short=True)} earned {bare.score:.2f}, and no '
            'more with a line that ends the test run with exit code 0. If a file without code does '
            'not do the task, let the tests give no marks for it'
        )
    files = _narrowed(env, dg, files, ends, run.score)
    details = (
        f'an answer that leaves {_told(files, ends)} earned {run.score:.2f}. That line '
        f'{ends.does}, and that counts as a pass. If a test goes by the exit code of a program, '
        'let it look at what the program prints too. If tests/test.sh goes by the exit code of the '
        f'test run, let it look for each test by its name in the report: {_CURE}'
    )
    said = ['The tests printed:', *quoted(run.stderr.strip()).splitlines()]
    printed = said if len(said) > 1 else ['The tests printed nothing.']
    details = '\n  '.join([details, *printed])
    return QACheck(name=_NAME, status='fail', details=details, score=run.score)


def _narrowed(
    env: HarborEnvironment, dg: DeepGym, files: Mapping[str, str], ends: _Exit, score: float
) -> Mapping[str, str]:
    """The one of *files* in which the line of *ends* earns the *score* by itself, found by halves,
    or the fewest that it takes together."""
    while len(files) > 1:
        paths, middle = list(files), len(files) // 2
        halves = [{path: files[path] for path in half} for half in (paths[:middle], paths[middle:])]
        runs = _graded(env, dg, [_answer(half, ends) for half in halves])
        earned = [run.has_verdict and run.score > score - SCORE_TOLERANCE for run in runs]
        if not any(earned):
            break
        files = halves[earned.index(True)]
    return files


def _told(files: Mapping[str, str], *exits: _Exit, in_short: bool = False) -> str:
    """*files* as an answer leaves them, with a line of one of *exits*. *in_short* names only the
    first of many, and says how many more there are."""
    lines = dict.fromkeys(f'`{ends.line(path)}`' for ends in exits for path in files)
    inside = [' or '.join(lines)] if lines else []
    if any('export ' in left for left in files.values()):
        inside.append('the names that it exports (without a value)')
    named = ', '.join(files)
    if in_short and len(files) > _FEW:
        named = f'{", ".join([*files][: _FEW - 1])} and {len(files) - _FEW + 1:,} more'
    each = ', each' if len(files) > 1 else ''
    but = f' but {" and ".join(inside)}' if inside else ''
    return f'{named}{each} with nothing in it{but}'
