"""A control file QA cannot read as text fails the controls check, with the file named."""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.qa.controls import controls_check
from deepgym.registry import load_environment_dir


@pytest.mark.parametrize(
    ('spoil', 'why'),
    [
        (lambda path: path.write_bytes(b'\xff\xfe not UTF-8\n'), 'it is not UTF-8 text'),
        pytest.param(
            lambda path: path.chmod(0),
            'Permission denied',
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file'),
        ),
    ],
    ids=['not UTF-8', 'no one may read it'],
)
def test_a_control_file_that_cannot_be_read_fails_the_controls_check(
    spoil: Callable[[Path], object], why: str, tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('ledger', 'function', tmp_path)
    shortcut = gym / 'controls' / 'must_zero' / 'shortcut.py'
    shortcut.parent.mkdir(parents=True, exist_ok=True)
    shortcut.write_text('def solve(): return 0\n')
    spoil(shortcut)

    check = controls_check(load_environment_dir(gym), gym, local_dg, 1)

    assert check is not None
    assert (check.status, check.details) == (
        'fail',
        f'controls/must_zero/shortcut.py could not be read: {why}',
    )
