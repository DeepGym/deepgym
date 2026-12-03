"""A control folder QA cannot list fails the controls check, with the folder named."""

import os
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.controls import controls_check
from deepgym.registry import load_environment_dir

pytestmark = pytest.mark.skipif(os.geteuid() == 0, reason='root lists any folder')


def _gym(tmp_path: Path, kind: str) -> tuple[Path, Path]:
    """A function gym with one control of *kind*, and the folder that holds it."""
    gym = scaffold('ledger', 'function', tmp_path)
    folder = gym / 'controls' / kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'wrong.py').write_text('def solve(): return 0\n')
    return gym, folder


@pytest.mark.parametrize('kind', ['must_pass', 'must_fail', 'must_zero', ''])
def test_a_control_folder_that_cannot_be_listed_fails_the_controls_check(
    tmp_path: Path, local_dg: DeepGym, kind: str
) -> None:
    gym, folder = _gym(tmp_path, kind or 'must_fail')
    shut = folder if kind else folder.parent
    env = load_environment_dir(gym)
    shut.chmod(0)
    try:
        check = controls_check(env, gym, local_dg, 1)
    finally:
        shut.chmod(0o755)

    assert check is not None
    label = f'controls/{kind}' if kind else 'controls'
    assert (check.status, check.details) == (
        'fail',
        f'{label} could not be read: Permission denied',
    )


def test_qa_fails_a_gym_whose_must_fail_controls_it_cannot_read(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    # Before, the folder was skipped without a word, and the gym passed.
    gym, folder = _gym(tmp_path, 'must_fail')
    folder.chmod(0)
    try:
        report = run_qa(gym, local_dg, QAOptions(reruns=1))
    finally:
        folder.chmod(0o755)

    checks = {check.name: check for check in report.checks}
    assert report.status == checks['controls'].status == 'fail'
    assert checks['controls'].details == 'controls/must_fail could not be read: Permission denied'
