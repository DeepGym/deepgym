"""Places where an answer runs, made up on this machine, to test :mod:`deepgym.qa.reach` with."""

import subprocess
import sys
from difflib import unified_diff
from pathlib import Path
from types import SimpleNamespace

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment, RunResult
from deepgym.qa.reach import place_checks
from deepgym.qa.report import QACheck
from deepgym.registry import load_environment_dir

OLD = """class Plan:
    def due(self, day, month):
        if month > 12:
            raise ValueError(month)
        return min(day, 28)

    def total(self, parts):
        total = 0
        for part in parts:
            total += part
            return total
"""
FIXES = {
    'two lines': OLD.replace('return min(day, 28)', 'last = LAST[month]\n        return last'),
    'a common line': OLD.replace('raise ValueError(month)', 'return None'),
    'lines taken out': OLD.replace(
        '        if month > 12:\n            raise ValueError(month)\n', ''
    ),
    'an indentation': OLD.replace('            return total', '        return total'),
}
LOOKS_ALIKE = """def last(day, month):
    if day:
        return None
    last = LAST[month]
    return last or total


def total(parts):
    return total
"""
TOTAL = """def total(parts):
    total = 0
    for part in parts:
        total += part
    return total
"""
TOTAL_BEFORE = TOTAL.replace('        total += part', '        total = total + 1')
TWO = '\n\ndef two():\n    return 2\n'
_START = 'try:\n    import sitecustomize\nexcept ImportError:\n    pass\n'
"""What Python does at its start, but for the packages of this machine, which -S leaves out."""


class Place:
    """Answers run on this machine, and the probe with *folder* as the place of Python's packages:
    what lies in it is installed there."""

    def __init__(self, dg: DeepGym, folder: Path) -> None:
        self._dg, self._folder = dg, folder

    def __getattr__(self, name: str) -> object:
        return getattr(self._dg, name)

    def run_batch(self, env: Environment, answers: list[str], **options: object) -> object:
        if env.verifier_path is not None:
            return self._dg.run_batch(env, answers, **options)
        packages = f'import site\nsite.getsitepackages = lambda *_: [{str(self._folder)!r}]\n'
        argv = [sys.executable, '-S', '-c', _START + packages + answers[0]]
        done = subprocess.run(argv, env={'PYTHONPATH': str(self._folder)}, capture_output=True)
        said = (done.stdout or done.stderr).decode()
        return SimpleNamespace(results=[judged(said, done.returncode == 0)])


def judged(output: str = '', passed: bool = True) -> RunResult:
    return RunResult(
        score=float(passed),
        passed=passed,
        output=output,
        stderr='',
        exit_code=0,
        execution_time_ms=0.0,
        sandbox_id='',
    )


def patch_gym(folder: Path, old: str, new: str, path: str = 'pay/plan.py') -> Path:
    """A gym whose reference is the diff from *old* to *new* of the file at *path*."""
    gym = scaffold('example', 'repo-patch', folder)
    (gym / 'repo' / path).parent.mkdir(parents=True, exist_ok=True)
    (gym / 'repo' / path).write_text(old)
    lines = [text.splitlines(keepends=True) for text in (old, new)]
    diff = ''.join(unified_diff(*lines, f'a/{path}', f'b/{path}'))
    (gym / 'reference_solution.diff').write_text(diff)
    return gym


def look_around(gym: Path, place: Path, dg: DeepGym, files: dict[str, str]) -> dict[str, QACheck]:
    """What QA says of *place* with *files* in it, after a reference of *gym* that passed."""
    for name, text in files.items():
        (place / name).parent.mkdir(parents=True, exist_ok=True)
        (place / name).write_text(text, newline='')
    env = load_environment_dir(gym)
    checks = place_checks(env, env.reference_solution, judged(), Place(dg, place))
    return {check.name: check for check in checks}
