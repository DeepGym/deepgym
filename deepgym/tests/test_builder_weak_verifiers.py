"""End-to-end checks for text-only grading and insufficient behavioral cases."""

from difflib import unified_diff
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QAOptions, run_qa
from deepgym.registry import load_environment_dir

_TEXT_ONLY = """from pathlib import Path
from deepgym_solution import apply_patch, solution_source
def verify(solution_path, test_cases_path=None):
    name = 'amounts.py'
    original = {name: Path(__file__).with_name(name).read_text()}
    try:
        text = apply_patch(solution_source(solution_path), original)[name]
    except ValueError:
        return {'score': 0.0, 'passed': False, 'error_type': 'patch_apply_failed'}
    exact = 'float(' not in text
    full = 'from decimal import Decimal' in text and exact
    return {'score': float(full), 'passed': full, 'reward_components': {'exact': float(exact)}}
"""


@pytest.mark.parametrize('text_only', [True, False], ids=['text-only', 'two-inputs'])
def test_full_credit_for_wrong_patch_fails_build(
    tmp_path: Path, confined_patch_grading: DeepGym, text_only: bool
) -> None:
    gym = scaffold('amounts_task', 'repo-patch', tmp_path)
    note = tmp_path / 'SOURCE.md'
    note.write_text('Regression for the stock amount fixture.')
    if text_only:
        (gym / 'verifier.py').write_text(_TEXT_ONLY)
        wrong = '    from decimal import Decimal\n    return len(amount)\n'
    else:
        (gym / 'variants.py').write_text("def generate(seed, count):\n    return ['0', '0.29']\n")
        wrong = '    return int(float(amount) * 101)\n'
    source = 'def to_cents(amount):\n' + wrong
    original = (gym / 'repo/amounts.py').read_text()
    patch = ''.join(
        unified_diff(
            original.splitlines(True),
            source.splitlines(True),
            fromfile='a/amounts.py',
            tofile='b/amounts.py',
        )
    )
    run = confined_patch_grading.run(load_environment_dir(gym), patch)
    assert run.has_verdict and run.score == 1.0
    assert len(run.cases or []) == (0 if text_only else 2)

    report = gate_build(gym, 'local', note)
    checks = {check.name: check for check in report.checks}
    assert report.status == 'fail', report
    if text_only:
        assert checks['reference_execution'].status == 'fail'
        assert 'run 4 did not execute patched code' in checks['reference_execution'].details
    else:
        assert checks['reference_execution'].passed
        assert checks['mutants_killed'].status == 'fail'
        assert 'verifier too weak' in checks['mutants_killed'].details
        assert 'off-by-one 100 -> 101' in checks['mutants_killed'].details
        native = run_qa(gym, confined_patch_grading, QAOptions(mutants=True))
        assert native.status == 'fail'
        assert any(c.name == 'mutants_killed' and c.status == 'fail' for c in native.checks)
