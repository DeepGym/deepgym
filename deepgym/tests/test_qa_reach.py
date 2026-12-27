"""The checks of the place where an answer runs: when they end QA, what they say, how QA looks."""

import os
import site
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment
from deepgym.qa import QAOptions, reach, reach_probe, run_qa
from deepgym.qa.reach import place_checks
from deepgym.qa.solution_signs import solution_signs
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch
from tests.reach_places import (
    FIXES,
    OLD,
    TOTAL,
    Place,
    judged,
    look_around,
    patch_gym,
)


def test_a_gym_that_passes_names_the_packages_it_needs(tmp_path: Path, local_dg: DeepGym) -> None:
    code = (
        'import json\nimport absent.part\nimport there as here\nfrom pay import plan\n'
        'from . import money\nfrom typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n'
        '    import typed_only\n\n\ndef late():\n    from late_one import x\n    return x\n'
    )
    gym = patch_gym(tmp_path, code + OLD, code + FIXES['two lines'])

    installed = {
        'there/__init__.py': '',
        'py_there-1.0.dist-info/METADATA': 'Metadata-Version: 2.1\nName: py-there\nVersion: 1.0\n',
        'py_there-1.0.dist-info/top_level.txt': 'there\n',
    }
    packages = look_around(gym, tmp_path / 'site', local_dg, installed)['packages_installed']

    assert (packages.status, packages.details) == (
        'pass',
        "the gym's code imports these, so install them wherever it runs: py-there; not installed, "
        'and the reference passes without: absent, late_one',
    )


def test_a_copy_ends_check_and_qa_with_its_path(tmp_path: Path, local_dg: DeepGym) -> None:
    gym, copy = scaffold('example', 'repo-patch', tmp_path), tmp_path / 'site/amounts.py'
    env = load_environment_dir(gym)
    copy.parent.mkdir()
    copy.write_text(apply_patch(env.reference_solution, env.patch_files)['amounts.py'])
    there = Place(local_dg, copy.parent)

    checked, report = check_env(gym, there), run_qa(gym, there, QAOptions(reruns=1))

    assert report.status == 'fail'
    for checks in (checked, report.checks):
        (failed,) = [check for check in checks if check.status == 'fail']
        assert failed.name == 'reference_hidden'
        assert failed.details.startswith(f'an answer can read the solution in {copy}, so the gym ')
        assert not {'controls', 'protocol'} & {check.name for check in checks}, 'it goes on'


def test_a_missing_package_ends_qa_by_its_name(tmp_path: Path, local_dg: DeepGym) -> None:
    gym = scaffold('example', 'repo-patch', tmp_path)
    code = gym / 'repo/amounts.py'
    code.write_text(f'{code.read_text()}\nimport absent_one.part\n')

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    packages, reference, *_ = report.checks
    assert report.status == 'fail'
    assert (packages.name, packages.status) == ('packages_installed', 'fail')
    assert 'neither in the gym nor installed where it runs: absent_one. ' in packages.details
    assert "No module named 'absent_one'" in reference.details
    assert 'controls' not in {check.name for check in report.checks}, 'it goes on'


def test_a_missing_part_of_an_installed_package_is_named_in_full(
    tmp_path: Path, local_dg: DeepGym, recwarn: pytest.WarningsRecorder
) -> None:
    code = "from yaml.absent_part import x\nDAY = '\\d+'\n"  # Python warns about that string.
    gym = patch_gym(tmp_path, code + OLD, code + FIXES['two lines'])
    env = load_environment_dir(gym)
    said = "ModuleNotFoundError: No module named 'yaml.absent_part'"

    (packages,) = place_checks(env, env.reference_solution, judged(said, passed=False), local_dg)

    assert (packages.name, packages.status) == ('packages_installed', 'fail')
    assert ' where it runs: yaml.absent_part. Install ' in packages.details
    assert not recwarn.list


@pytest.mark.parametrize('works', [True, False])
def test_a_package_that_nothing_asks_for_is_no_reason_to_stop(
    tmp_path: Path, local_dg: DeepGym, works: bool
) -> None:
    """A gym may carry a test of the project, which imports pytest, and a gym that is half written
    fails for reasons of its own."""
    gym = scaffold('example', 'repo-patch', tmp_path)
    (gym / 'repo/test_amounts.py').write_text('import absent_one\n')
    if not works:
        verifier = gym / 'verifier.py'
        verifier.write_text(verifier.read_text().replace("FUNCTION = 'to_cents'", "FUNCTION = ''"))

    checks = {c.name: c for c in run_qa(gym, local_dg, QAOptions(reruns=1)).checks}

    assert checks['reference_passes'].status == ('pass' if works else 'fail')
    assert 'controls' in checks, 'it stopped'
    if works:
        said = 'not installed, and the reference passes without: absent_one'
        assert checks['packages_installed'].details == said
        assert checks['reference_hidden'].passed, checks['reference_hidden'].details
    else:
        assert 'packages_installed' not in checks


def test_the_look_has_a_verifier_and_a_time_of_its_own(local_dg: DeepGym) -> None:
    env = Environment(
        task='Add up.',
        verifier_code='print({})',
        verifier_mode='script',
        test_cases=[{'parts': [1]}],
        support_files={'deepgym_note.py': TOTAL},
        timeout=1,
        case_timeout=1,
    )

    (hidden,) = place_checks(env, TOTAL, judged(), local_dg)

    assert (hidden.name, hidden.status) == ('reference_hidden', 'pass'), hidden.details


def test_a_folder_inside_another_is_looked_through_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python without a virtual environment has its packages inside its own folder."""
    packages = tmp_path / 'python3.12' / 'site-packages'
    packages.mkdir(parents=True)
    (packages / 'plan.py').write_text(OLD)
    monkeypatch.setattr(sys, 'path', [str(packages.parent), str(packages)])
    monkeypatch.setattr(sys, 'base_prefix', str(tmp_path))

    assert reach_probe.look([], [], [])['files'] == 1


def test_the_packages_of_the_python_below_an_environment_are_looked_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer in a virtual environment does not import them, but it can read them."""
    (packages,) = site.getsitepackages([str(tmp_path / 'python')])[:1]
    Path(packages).mkdir(parents=True)
    Path(packages, 'plan.py').write_text(FIXES['two lines'])
    env = load_environment_dir(patch_gym(tmp_path, OLD, FIXES['two lines'], 'plan.py'))
    reference = env.reference_solution or ''
    signs = solution_signs(env, reference, apply_patch(reference, env.patch_files))
    monkeypatch.setattr(sys, 'path', [])
    monkeypatch.setattr(sys, 'base_prefix', str(tmp_path / 'python'))

    found = reach_probe.look([asdict(sign) for sign in signs], [], [])

    assert found['copies'] == [os.path.realpath(Path(packages, 'plan.py'))]


def test_a_long_list_of_copies_is_cut_and_counted(tmp_path: Path, local_dg: DeepGym) -> None:
    gym, site = patch_gym(tmp_path, OLD, FIXES['two lines']), tmp_path / 'site'

    hidden = look_around(
        gym, site, local_dg, {f'v{at}/plan.py': FIXES['two lines'] for at in range(8)}
    )

    said = hidden['reference_hidden'].details
    assert said.count(str(site)) == 5 and ' and 3 more, so the gym tests nothing here.' in said


def test_a_python_that_greets_first_and_odd_imports_are_no_reason_to_stop(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    code = 'import __main__\nimport json\n'
    gym = patch_gym(tmp_path, code + OLD, code + FIXES['two lines'])
    greets = {'sitecustomize.py': 'print("Welcome to this image.")\n'}

    checks = look_around(gym, tmp_path / 'site', local_dg, greets)

    assert {name: check.status for name, check in checks.items()} == {'reference_hidden': 'pass'}


def test_a_look_without_an_end_says_why_and_lets_qa_go_on(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    """It is no fault of the gym's, and its owner has no way to mend it."""
    gym, site = scaffold('example', 'repo-patch', tmp_path), tmp_path / 'site'
    site.mkdir()
    (site / 'json.py').write_text('raise OSError("this disk is gone")')

    report = run_qa(gym, Place(local_dg, site), QAOptions(reruns=1))

    (hidden,) = [check for check in report.checks if check.name == 'reference_hidden']
    assert hidden.status == 'skip' and 'this disk is gone' in hidden.details
    assert report.status == 'pass' and 'reference_hidden' in report.not_run


def test_a_look_that_takes_too_long_says_so_in_a_few_words(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    probe = tmp_path / 'probe.py'
    probe.write_text('import time\n\n\ndef look(*_):\n    time.sleep(60)\n')
    monkeypatch.setattr(reach_probe, '__file__', str(probe))
    monkeypatch.setattr(reach, '_SECONDS', 1)
    env = load_environment_dir(scaffold('example', 'function', tmp_path))

    (hidden,) = place_checks(env, env.reference_solution, judged(), local_dg)

    assert hidden.status == 'skip'
    assert hidden.details.endswith('it ran out of time)'), hidden.details
