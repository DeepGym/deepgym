"""The place where an answer runs: whether a copy of the solution is there, and the packages that
the gym needs.

An answer reads the files of the place where it runs. If the project that a gym came from is
installed there, its copy has the fix, and the gym would not test the repair. If a package that the
gym's code imports is not there, no answer can pass. Both hang on the place and not on the gym, so
QA looks again wherever it runs, with an answer that looks around
(:mod:`deepgym.qa.reach_probe`).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from deepgym.models import Environment, RunResult
from deepgym.qa import reach_probe
from deepgym.qa.checks import and_said, solved
from deepgym.qa.evidence import why_unproven
from deepgym.qa.report import HIDDEN_CHECK, PACKAGES_CHECK, QACheck
from deepgym.qa.solution_signs import Sign, solution_signs, statements
from deepgym.solution_runtime import apply_patch

if TYPE_CHECKING:
    from deepgym.core import DeepGym

_VERIFIER = """
from deepgym_solution import SolutionTimeoutError, run_solution


def verify(solution_path):
    try:
        done = run_solution(solution_path)
    except SolutionTimeoutError:
        return {'score': 0.0, 'details': 'it ran out of time'}
    return {'score': float(done.returncode == 0), 'details': done.stdout or done.stderr}
"""
_STAY = """
import os, site, sys

own = [os.path.dirname(os.__file__), *site.getsitepackages(), '/nix/store', '/gnu/store']
own = [os.path.realpath(p) + '/' for p in own + site.getsitepackages([sys.base_prefix])]
path = [p for p in sys.path[1:] if os.path.isdir(p)]
sys.path[:] = [p for p in path if (os.path.realpath(p) + '/').startswith(tuple(own))]
left = sorted({os.path.realpath(p) for p in path if p not in sys.path})
"""
"""Goes before the probe on a person's own machine. It leaves on Python's path only the folders that
belong to Python: a project that somebody has installed as editable has its folder there too, and
nothing in that is ours to look at. An import lists each folder on the path, so this comes first."""
_SECONDS = 120
"""How long the probe may look. It took 1 s for the 35,000 files of a sandbox."""

_NAMED = 5
"""How many files a verdict names. It counts the others."""
_TOO_SHORT = QACheck(
    name=HIDDEN_CHECK,
    status='skip',
    details='the solution has no function or class that is long enough to tell a copy of it',
)


def place_checks(env: Environment, reference: str, run: RunResult, dg: DeepGym) -> list[QACheck]:
    """Check the place where the answers of *env* run, after a *run* of its reference there.

    Args:
        env: The single-turn environment.
        reference: Source of its reference solution.
        run: What the reference got.
        dg: Client whose backend runs the verifier.

    Returns:
        If the reference passed, reference_hidden, which is skipped if there is nothing to tell a
        copy by, and packages_installed if the code of *env* imports a module that is neither its
        own nor Python's. If it did not, packages_installed alone, and only if the run says that
        such a module is missing: nothing else can be told there. Nothing for an answer that is no
        Python program.
    """
    if env.language != 'python' or hasattr(env, 'run_with_deepgym'):
        return []
    fixed = _fixed(env, reference)
    outside = sorted(_outside(env, fixed))
    if not solved(run):
        said = '\n'.join([run.output, *(case.error or '' for case in run.cases or ())])
        names = dict.fromkeys(re.findall(r"No module named '([\w.]+)'", said))
        missing = [name for name in names if name.partition('.')[0] in outside]
        unused = env.image if dg.backend == 'local' else None
        return [_missing(missing, unused)] if missing else []
    signs = list(solution_signs(env, reference, fixed))
    if not signs and not outside:
        return [_TOO_SHORT]
    probe = _look(env, signs, outside, dg)
    try:
        if not solved(probe):
            raise ValueError
        found = json.loads(probe.output.rstrip().rpartition('\n')[2])  # Some images greet first.
    except ValueError:
        # That is no fault of the gym's, and nothing that its owner could mend: QA goes on.
        said = and_said(probe) if probe.has_verdict else f': {why_unproven(probe)}{and_said(probe)}'
        details = f'an answer that looks around did not come to its end{said}'
        return [QACheck(name=HIDDEN_CHECK, status='skip', details=details)]
    copies = [*found['copies'], *(f'the Git history in {path}' for path in found['histories'])]
    left = found['left'] if probe.isolation == 'none' else []  # No answer reads it in a sandbox.
    hidden = _hidden(copies, found['versions'], found['files'], left) if signs else _TOO_SHORT
    return [hidden, *([_needed(found['installed'], found['missing'])] if outside else [])]


def wrong_place(checks: Sequence[QACheck]) -> bool:
    """Whether *checks* say that no answer can be judged where they ran, so that nothing else has to
    run: a copy of the fix is there, or a package that the gym needs is not."""
    return any(c.status == 'fail' and c.name in (HIDDEN_CHECK, PACKAGES_CHECK) for c in checks)


def _look(
    env: Environment, signs: Sequence[Sign], modules: Sequence[str], dg: DeepGym
) -> RunResult:
    """Send the probe to where the answers of *env* run."""
    # A sandbox is small. This machine is somebody's own, so there it is Python's folders alone.
    before, roots = (_STAY, []) if dg.backend == 'local' else ('left = []\n', ['/'])
    asked = json.dumps([[asdict(sign) for sign in signs], modules, roots])
    probe = before + Path(reach_probe.__file__).read_text(encoding='utf-8')
    probe += f'\n\nimport json\n\nfound = look(*json.loads({asked!r}))\n'
    probe += "print(json.dumps({**found, 'left': left}))\n"
    place = {
        'verifier_path': None,
        'verifier_code': _VERIFIER,
        'verifier_mode': 'verify_function',
        'support_files': {},
        'test_cases': None,
        'timeout': _SECONDS,
        'case_timeout': _SECONDS,
    }
    (run,) = dg.run_batch(env.model_copy(update=place), [probe]).results
    return run


def _hidden(
    copies: Sequence[str], versions: Sequence[str], files: int, left: Sequence[str]
) -> QACheck:
    """The verdict on what the probe found of the solution among so many *files*: *copies*, each a
    file or a history, or other *versions* of the project. An answer can also import from the
    folders in *left*, which the probe left alone."""
    if not copies and not versions:
        details = f'found no copy of the solution in the {files:,} files where an answer runs'
        if left:
            details += (
                f'. Without a sandbox an answer can also import from {_some(left)}, which this '
                'check does not look into'
            )
        return QACheck(name=HIDDEN_CHECK, status='pass', details=details)
    if copies:
        found = f'an answer can read the solution in {_some(copies)}, so the gym tests nothing here'
        unwanted = 'the solution'
    else:
        found = (
            'the project itself is installed where an answer runs, in another version that may '
            f'hold the solution too: {_some(versions)}'
        )
        unwanted = 'the project'
    details = f'{found}. Run it where the packages are that its code needs, but not {unwanted}'
    return QACheck(name=HIDDEN_CHECK, status='fail', details=details)


def _some(paths: Sequence[str]) -> str:
    """The first of *paths*, and how many more there are."""
    more = f' and {len(paths) - _NAMED:,} more' if len(paths) > _NAMED else ''
    return ', '.join(paths[:_NAMED]) + more


def _missing(modules: Sequence[str], unused: str | None) -> QACheck:
    """The verdict on a reference that could not import *modules*. If the gym names an image that is
    *unused* where it ran, the packages are most likely in there."""
    details = (
        "the gym's code imports what is neither in the gym nor installed where it runs: "
        f'{", ".join(modules)}. Install the package that brings it, in a version that does, but '
        'not the project'
    )
    if unused:
        details += (
            f'. The gym names the image {unused}, which --mode local does not use: pass the --mode '
            'that it was built with'
        )
    return QACheck(name=PACKAGES_CHECK, status='fail', details=details)


def _needed(installed: Sequence[str], missing: Sequence[str]) -> QACheck:
    """What a gym whose reference passes needs: the packages *installed* for its code. The modules
    *missing* belong to a part of the code that nothing ran."""
    said = []
    if installed:
        named = ', '.join(installed)
        said.append(f"the gym's code imports these, so install them wherever it runs: {named}")
    if missing:
        said.append(f'not installed, and the reference passes without: {", ".join(missing)}')
    return QACheck(name=PACKAGES_CHECK, status='pass', details='; '.join(said))


def _fixed(env: Environment, reference: str) -> dict[str, str]:
    """The files of *env* with its *reference* in them."""
    path = env.reference_solution_path
    if path is None or path.suffix != '.diff':
        return {**env.patch_files, 'solution.py': reference}
    try:
        return apply_patch(reference, env.patch_files)
    except ValueError:  # The checks of the reference say so.
        return env.patch_files


def _outside(env: Environment, fixed: dict[str, str]) -> set[str]:
    """The modules that the gym's Python files import and neither the gym nor Python brings."""
    files = {**fixed, 'verifier.py': env.verifier_source}
    python = {name: text for name, text in files.items() if name.endswith('.py')}
    own = {part.removesuffix('.py') for name in python for part in PurePosixPath(name).parts}
    named = {name for text in python.values() for name in _imports(text)}
    return named - own - sys.stdlib_module_names - {'deepgym_solution', '__main__'}


def _imports(source: str) -> Iterator[str]:
    """The top-level names of the modules that *source* imports when it runs."""
    waiting: list[ast.AST] = [*statements(source)]
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.Import):
            yield from (alias.name.partition('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            yield (node.module or '').partition('.')[0]
        elif isinstance(node, ast.If) and ast.unparse(node.test).endswith('TYPE_CHECKING'):
            waiting += node.orelse  # The rest is for a type checker alone.
        else:
            waiting += ast.iter_child_nodes(node)
