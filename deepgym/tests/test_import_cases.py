"""``deepgym check`` and ``deepgym qa`` ask each verifier for its cases, those of an imported
benchmark too."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.judge import ALLOW_UNSANDBOXED_ENV, local_isolation_kind
from deepgym.models import Environment
from deepgym.qa.protocol import protocol_check

scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

import import_bigcodebench  # noqa: E402
import import_evalplus  # noqa: E402
import import_humaneval  # noqa: E402
import import_mbpp  # noqa: E402

_RIGHT = 'def square(n):\n    return n * n\n'
_WRONG = 'def square(n):\n    return n\n'
_UNITTEST = (
    'import unittest\n\n\nclass TestCases(unittest.TestCase):\n'
    '    def test_two(self):\n        self.assertEqual(square(2), 4)\n'
)
_VERIFIERS = {
    'HumanEval': import_humaneval.generate_verifier(
        't', 'square', 'def square(n):\n    "It."\n', 'def check(f):\n    assert f(2) == 4\n'
    ),
    'MBPP': import_mbpp.generate_verifier('t', ['assert square(2) == 4'], [], '', _RIGHT),
    'EvalPlus': import_evalplus.generate_evalplus_verifier('t', 'square', [[2]], [], [4], atol=0),
    'BigCodeBench': import_bigcodebench.generate_verifier('t', 'square', _UNITTEST, []),
}


@pytest.mark.parametrize('verifier', _VERIFIERS.values(), ids=_VERIFIERS)
def test_an_imported_verifier_names_its_cases(
    verifier: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if local_isolation_kind() == 'macos':  # Which refuses what BigCodeBench's verifier starts.
        monkeypatch.setattr('deepgym.judge.local_isolation_kind', lambda: 'none')
        monkeypatch.setenv(ALLOW_UNSANDBOXED_ENV, '1')
    env, dg = Environment(task='t', verifier_code=verifier), DeepGym(mode='local')

    results = [dg.run(env, answer) for answer in (_RIGHT, _WRONG, 'square = (', '')]

    assert [result.passed for result in results] == [True, False, False, False]
    assert protocol_check(results).passed, protocol_check(results).details
    for result in results[1:]:
        (case,) = result.cases
        assert case.error == result.output
