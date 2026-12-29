"""How a patch is picked out of what a model wrote, which happens on the host."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.benchmark_envs import PatchVerifier
from deepgym.cybergym_artifacts import extract_patch
from tests.test_patch_tampering import _CALC, _FIX, _diff, _env

_DIFF = 'diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-1\n+2\n'
_BOTH = pytest.mark.parametrize(
    'extract', [PatchVerifier.extract_patch, extract_patch], ids=['a repository', 'CyberGym']
)
_BLANK = pytest.mark.parametrize('blank', [' \n', '\n'], ids=['with a space', 'empty'])


@_BOTH
@pytest.mark.parametrize('blank', ['\n', '\f\n', '\u2003\n'], ids=['lines', 'form feeds', 'odd'])
def test_a_long_answer_is_read_in_no_time(extract: Callable[[str], str], blank: str) -> None:
    """Nothing else is graded meanwhile, and nobody's clock runs."""
    started = time.perf_counter()
    extract('```diff' + blank * 40_000)
    assert time.perf_counter() - started < 1


@_BOTH
@pytest.mark.parametrize('rest', ['\n', '  \n', '\r\n', '\n\n \n'])
@pytest.mark.parametrize('fence', ['```diff', '```PATCH', '```'])
def test_a_fenced_diff_is_found(extract: Callable[[str], str], fence: str, rest: str) -> None:
    assert extract(f'Here you go:\n{fence}{rest}{_DIFF}```\nDone.') == _DIFF


@_BOTH
@_BLANK
@pytest.mark.parametrize(
    ('form', 'behind'), [('{}', ''), ('```diff\n{}```', ''), ('Fix:\n```\n{}\n\n```\n', '\n\n')]
)
def test_blank_lines_at_the_end_of_a_diff_stay(
    extract: Callable[[str], str], blank: str, form: str, behind: str
) -> None:
    diff = _DIFF + blank * 2

    assert extract(form.format(diff)) == diff + behind


@_BLANK
def test_a_right_fix_that_ends_in_blank_lines_scores_in_full(
    tmp_path: Path, sandbox_dg: DeepGym, blank: str
) -> None:
    """They are lines of its last hunk here, which git refuses without them. Git writes them with a
    space, which a model may leave out."""
    env = _env(tmp_path, {'calc.py': f'{_CALC}\n\n'})
    fix = _diff(Path(env.repo_dir), {'calc.py': f'{_FIX["calc.py"]}\n\n'})
    assert fix.endswith('b\n \n \n')
    answer = fix.removesuffix(' \n' * 2) + blank * 2

    result = sandbox_dg.run(env, f'```diff\n{answer}\n```')

    assert (result.score, result.error_type) == (1.0, None)
