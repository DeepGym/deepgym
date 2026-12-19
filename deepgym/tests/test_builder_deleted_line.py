"""Check the packaged repo-patch control even after an author replaces its workspace copy."""

from pathlib import Path

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.registry import load_environment_dir


def test_deleted_comparison_cannot_substitute_for_correct_case_outputs(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('length_task', 'repo-patch', tmp_path)
    note = tmp_path / 'SOURCE.md'
    note.write_text('QA regression for the packaged repo-patch example.')
    control = gym / 'controls/must_zero/input_length.diff'
    packaged = control.read_text()
    replacement = '--- a/amounts.py\n+++ b/amounts.py\n@@ -4,0 +5 @@\n+    return 0\n'
    control.write_text(replacement)
    # The buggy grader runs the cases but decides the score from the patch text.
    with (gym / 'verifier.py').open('a', encoding='utf-8') as verifier:
        verifier.write("""
grade_cases = verify
def verify(solution_path, test_cases_path=None):
    result = grade_cases(solution_path, test_cases_path)
    if not result.get('error_type'):
        removed = "-    return int(float(amount.replace(',', '')) * 100)"
        full = removed in solution_source(solution_path).splitlines()
        result.update(score=float(full), passed=full)
    return result
""")
    wrong = local_dg.run(load_environment_dir(gym), packaged)
    assert wrong.has_verdict and wrong.score == 1.0
    assert wrong.cases and len(wrong.cases) == 62
    assert not any(case.passed for case in wrong.cases)
    report = gate_build(gym, 'local', note)
    assert report.status == 'fail', report
    failure = next(check for check in report.checks if check.name == 'controls')
    assert failure.status == 'fail'
    assert 'verifier score inconsistent with its cases' in failure.details
    assert '0/62' in failure.details
    assert control.read_text() == replacement
