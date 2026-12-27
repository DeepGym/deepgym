"""What tells a copy of a gym's solution, or the project itself, from other code."""

import os
import textwrap
from pathlib import Path
from textwrap import indent

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.qa.old_code import BEFORE_FIX
from deepgym.qa.report import QACheck
from deepgym.qa.solution_signs import _folder
from tests.reach_places import (
    FIXES,
    LOOKS_ALIKE,
    OLD,
    TOTAL,
    TOTAL_BEFORE,
    TWO,
    look_around,
    patch_gym,
)


def _named(check: QACheck, place: Path, files: dict[str, str]) -> set[str]:
    """Which of the *files* in *place* the *check* names."""
    said = check.details.replace(',', ' ').replace('. ', ' ').split()
    return {name for name in files if str(place / name) in said}


@pytest.mark.parametrize('new', FIXES.values(), ids=FIXES)
def test_a_copy_of_the_fix_is_found_wherever_it_lies(
    tmp_path: Path, local_dg: DeepGym, new: str
) -> None:
    gym, site = patch_gym(tmp_path, OLD, new), tmp_path / 'site'
    later = f'import os\n\n{new}\n\ndef more():\n    return os.name\n'.replace('\n', '\r\n')
    files = {
        'pay/plan.py': new,
        'app/pay/plan.py': later,
        'before/pay/plan.py': OLD,
        'other/plan.py': LOOKS_ALIKE,
        'pay/notes.txt': new,
    }

    hidden = look_around(gym, site, local_dg, files)['reference_hidden']

    assert hidden.status == 'fail'
    assert _named(hidden, site, files) == {'pay/plan.py', 'app/pay/plan.py'}, hidden.details


_REWRITTEN = OLD.replace('return min(day, 28)', 'return self.calendar.day(day, month)')


@pytest.mark.parametrize('path', ['pay/plan.py', 'src/pay/plan.py'])
@pytest.mark.parametrize(
    ('installed', 'status'),
    [
        ({'pay/plan.py': _REWRITTEN}, 'fail'),
        ({'pay/plan.py': OLD}, 'pass'),
        ({'pay/plan.py': 'def plan():\n    return []\n'}, 'pass'),
        ({'other/_vendor/pay/plan.py': _REWRITTEN}, 'pass'),
    ],
    ids=['a later version', 'the old code', 'another project', 'not under its name'],
)
def test_the_project_itself_must_not_be_installed(
    tmp_path: Path, local_dg: DeepGym, installed: dict[str, str], status: str, path: str
) -> None:
    """A later version may have other lines where the fix was, and still work."""
    gym, site = patch_gym(tmp_path, OLD, FIXES['two lines'], path), tmp_path / 'site'

    hidden = look_around(gym, site, local_dg, installed)['reference_hidden']

    assert hidden.status == status, hidden.details
    if status == 'fail':
        assert hidden.details.startswith('the project itself is installed where an answer runs, ')
        assert _named(hidden, site, installed) == {'pay/plan.py'}


@pytest.mark.parametrize(
    ('old', 'new'),
    [
        ('__version__ = "1.0"\n', '__version__ = "1.1"\n'),
        ('import os\nimport re\n', 'import os\nfrom re import match\nimport sys\n'),
    ],
    ids=['a version', 'imports'],
)
def test_lines_that_many_files_have_tell_no_copy(
    tmp_path: Path, local_dg: DeepGym, old: str, new: str
) -> None:
    gym = patch_gym(tmp_path, old, new, 'pay/__init__.py')

    hidden = look_around(gym, tmp_path / 'site', local_dg, {'other/__init__.py': new})

    assert hidden['reference_hidden'].passed, hidden['reference_hidden'].details


_CORE = {'pay/__init__.py': '', 'pay/core/__init__.py': ''}


@pytest.mark.parametrize(
    ('beside', 'installed', 'status'),
    [
        ([], {**_CORE, 'pay/core/days.py': _REWRITTEN}, 'fail'),
        (['days.py'], {**_CORE, 'pay/core/days.py': _REWRITTEN}, 'fail'),
        ([], {**_CORE, 'pay/core/plan.py': 'from pay import days\n'}, 'fail'),
        ([], {**_CORE, 'pay/core/plan.py': OLD}, 'pass'),
        ([], {'core/__init__.py': '', 'core/plans.py': ''}, 'pass'),
        (['days.py'], {**_CORE, 'pay/core/loans.py': ''}, 'pass'),
    ],
    ids=[
        'the file has moved',
        'beside another',
        'the file is another',
        'the old code',
        'a package with the name of a folder',
        'another project of that name',
    ],
)
def test_the_project_is_known_by_the_package_of_the_file(
    tmp_path: Path, local_dg: DeepGym, beside: list[str], installed: dict[str, str], status: str
) -> None:
    site = tmp_path / 'site'
    gym = patch_gym(tmp_path, OLD, FIXES['two lines'], 'src/pay/core/plan.py')
    for name in ('../__init__.py', '__init__.py', *beside):
        (gym / 'repo/src/pay/core' / name).write_text('')

    hidden = look_around(gym, site, local_dg, installed)['reference_hidden']

    assert hidden.status == status, hidden.details
    if status == 'fail':
        assert f'hold the solution too: {site / "pay/core"}. ' in hidden.details


@pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file')
def test_a_project_that_answers_cannot_read_is_not_installed_for_them(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    """As DeepGym's own package, which its sandbox closes to them, for a gym made from DeepGym."""
    gym, site = patch_gym(tmp_path, OLD, FIXES['two lines']), tmp_path / 'site'
    files = {'pay/__init__.py': '', 'pay/plan.py': f'{OLD}{TWO}'}
    assert look_around(gym, site, local_dg, files)['reference_hidden'].status == 'fail'
    for name in files:
        (site / name).chmod(0)

    assert look_around(gym, site, local_dg, {})['reference_hidden'].status == 'pass'


@pytest.mark.parametrize(
    ('path', 'package', 'folder'),
    [
        ('pay/core/plan.py', None, 'pay/core'),
        ('src/pay/core/plan.py', None, 'pay/core'),
        ('lib/pay/core/plan.py', 'lib/pay', 'pay/core'),
        ('lib/pay/src/plan.py', 'lib/pay', 'pay/src'),
    ],
    ids=['at the top', 'below src', 'at the first package', 'at a package above a src'],
)
def test_where_the_import_name_of_a_file_begins(
    path: str, package: str | None, folder: str
) -> None:
    files = {path, *([f'{package}/__init__.py'] if package else [])}
    assert _folder(path, files) == (folder, [])


@pytest.mark.parametrize('path', ['Lib/textwrap.py', 'pay/textwrap.py'])
def test_pythons_own_library_is_no_version_of_a_project(
    tmp_path: Path, local_dg: DeepGym, path: str
) -> None:
    """It is wherever an answer runs, so a gym from Python's repository could pass nowhere, nor one
    from a module that began as a copy of Python's."""
    old = f'{Path(textwrap.__file__).read_text()}\n\ndef lines(text):\n    return text\n'
    gym = patch_gym(tmp_path, old, old.replace('return text\n', 'return text.splitlines()\n'), path)

    hidden = look_around(gym, tmp_path / 'site', local_dg, {})['reference_hidden']

    assert hidden.passed, hidden.details


@pytest.mark.parametrize('ships_old_code', [True, False])
def test_a_copy_of_a_function_is_found_under_any_name(
    tmp_path: Path, local_dg: DeepGym, ships_old_code: bool
) -> None:
    gym, site = scaffold('example', 'function', tmp_path), tmp_path / 'site'
    (gym / 'reference_solution.py').write_text(f'import math\n\n\n{TOTAL}{TWO}')
    if ships_old_code:
        (gym / BEFORE_FIX).parent.mkdir(parents=True, exist_ok=True)
        (gym / BEFORE_FIX).write_text(TOTAL_BEFORE + TWO)
    files = {
        'sums.py': f'import re\n{TWO}\n\n{TOTAL}',
        'part.py': 'class Sums:\n' + indent(TOTAL.replace('(', '(self, '), '    '),
        'renamed.py': TOTAL.replace('def total', 'def add'),
        'before.py': TOTAL_BEFORE + TWO,
        'other.py': LOOKS_ALIKE,
    }

    hidden = look_around(gym, site, local_dg, files)['reference_hidden']

    # Without the old code, one function alone may be as old as the bug.
    found = {'sums.py', 'part.py'} if ships_old_code else {'sums.py'}
    assert _named(hidden, site, files) == found, hidden.details
