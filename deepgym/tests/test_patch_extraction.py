"""How a patch is picked out of what a model wrote, which happens on the host."""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from deepgym.benchmark_envs import PatchVerifier
from deepgym.cybergym_artifacts import extract_patch

_DIFF = 'diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-1\n+2\n'
_BOTH = pytest.mark.parametrize(
    'extract', [PatchVerifier.extract_patch, extract_patch], ids=['a repository', 'CyberGym']
)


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
