"""What a verifier costs the process that starts the runs, and what runs before its own code."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from deepgym.verifier_template import guard_crashes, parse_python, run_first

FUTURE = 'from __future__ import annotations\n'
VERIFY = 'def verify(solution_path, test_cases_path=None):\n    return 1.0\n'


@pytest.mark.parametrize(('verifier', 'times'), [(VERIFY, 1), (FUTURE + VERIFY, 2)])
def test_a_local_run_parses_its_verifier_no_more_than_needed(
    verifier: str, times: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # For its shape, and for the future imports if it has any. With 100 KB each time takes 10 ms,
    # and one process starts all runs: one time more made a benchmark a fifth slower.
    parse = Mock(side_effect=parse_python)
    monkeypatch.setattr('deepgym.verifier_template.parse_python', parse)

    result = DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), 'x = 1')

    assert result.score == 1.0
    assert parse.call_count == times


@pytest.mark.parametrize('future', ['', FUTURE])
@pytest.mark.parametrize('prepare', [str, guard_crashes])
def test_what_runs_first_comes_before_all_but_future_imports(
    prepare: Callable[[str], str], future: str
) -> None:
    script = run_first(prepare(f'"""A verifier."""\n{future}print(FIRST)\n'), 'FIRST = 1\n')

    before, after = script.split('FIRST = 1\n')
    assert before == future
    assert 'print(FIRST)' in after


def test_the_crash_guard_comes_first_also_if_the_verifier_holds_one() -> None:
    script = guard_crashes('print(1)\n' + guard_crashes('print(2)\n'))

    assert script.index('_dg_') < script.index('print(1)')
    assert run_first(script, 'FIRST = 1\n').count('FIRST = 1') == 1


def test_a_verifier_with_a_null_byte_never_runs(tmp_path: Path) -> None:
    # In a file, Python 3.10 skips the line after one. It refuses one only in a text that it parses.
    script = tmp_path / 'verifier.py'

    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        script.write_text(guard_crashes('# \0\nraise ValueError\n'))
        subprocess.run([sys.executable, str(script)], check=True)
