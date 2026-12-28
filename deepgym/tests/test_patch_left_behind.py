"""What the tests of a fix leave in the repository costs the fix nothing: the patch runner leaves
its clone to the sandbox, which goes as a whole."""

import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym import DeepGym
from deepgym.benchmark_envs import SWEBenchProEnvironment
from tests.conftest import RunnerSandbox
from tests.test_patch_tampering import _FIX, _PYTEST, _diff, _env, _git, _runner


@pytest.mark.parametrize(
    'leave',
    [
        pytest.param(
            '(for n in $(seq 3000); do mkdir $n; done) >/dev/null 2>&1 & until ls 9; do :; done',
            id='a-process-that-still-writes',
        ),
        # No Python can delete these with 64 files open at most, as here.
        pytest.param('for n in $(seq 100); do mkdir d && cd d; done', id='folders-in-one-another'),
    ],
)
def test_a_right_fix_scores_in_full_whatever_its_tests_leave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox_dg: DeepGym, leave: str
) -> None:
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    python = tmp_path / 'python3'
    python.write_text(f'#!/bin/sh\nulimit -n 64\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    sandbox = RunnerSandbox(str(python))
    monkeypatch.setattr('deepgym.core.open_sandbox', lambda provider, image: sandbox)
    env = _env(tmp_path)
    repo = Path(env.repo_dir)
    row = {
        'instance_id': 'left-1',
        'repo': 'fixture/calc',
        'repo_source': str(repo),
        'base_commit': _git(repo, 'rev-parse', 'HEAD').strip(),
        'test_patch': env.test_patch,
        'test_commands': [f'{_PYTEST} tests/test_calc.py', leave],
    }

    result = sandbox_dg.run(SWEBenchProEnvironment(), _diff(repo, _FIX), task=row)

    assert (result.score, result.error_type) == (1.0, None)


@pytest.mark.parametrize('error', [OSError, RecursionError])
def test_a_diff_that_cannot_be_undone_is_the_patchs_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    # Python 3.10 and 3.11 raise RecursionError for about 1,000 folders in one another.
    (tmp_path / 'tests/test_calc.py').mkdir(parents=True)
    monkeypatch.setattr(shutil, 'rmtree', Mock(side_effect=error('not deleted')))

    assert _runner()['_restore'](tmp_path, {'tests/test_calc.py': None}) == 'not deleted'
