"""Repo-patch QA must reject a grader that gives ordinary runs too few cases."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment, RunResult
from deepgym.registry import load_environment_dir

_LAUNCH_VIEW = """
from hashlib import sha256
from pathlib import Path
import sys

_root = Path(__file__).parent.parent
def relative(value):
    return value.replace(str(_root), '<run>')

launch = {
    'env': {
        key: '<per run>' if key in {'DEEPGYM_CONSULTED', 'DEEPGYM_DEADLINE'} else relative(value)
        for key, value in os.environ.items()
    },
    'argv': [relative(arg) for arg in sys.argv],
    'python': sys.executable,
    'cwd': relative(os.getcwd()),
    'files': sorted(str(path.relative_to(_root)) for path in _root.rglob('*')),
    'judge_sources': {
        str(path.relative_to(_root)): sha256(path.read_bytes()).hexdigest()
        for folder in ('judge', 'runtime') for path in (_root / folder).rglob('*.py')
    },
}
"""


def test_gate_rejects_probe_dependent_cases(
    tmp_path: Path, confined_patch_grading: DeepGym
) -> None:
    gym = scaffold('patch', 'repo-patch', tmp_path)
    note = tmp_path / 'SOURCE.md'
    note.write_text('Reported divergence between repo-patch QA and training.')
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(
            '\n_all_cases = generate\n'
            'def generate(seed, count):\n'
            "    if 'DEEPGYM_QA_PATCH_PROBE' in os.environ:\n"
            '        return _all_cases(seed, count)\n'
            "    return ['0', '0.29']\n"
        )
    env = load_environment_dir(gym)
    assert isinstance(env, Environment)
    shortcut = (gym / 'controls/must_zero/input_length.diff').read_text()
    shortcut = shortcut.replace('return len(amount)', 'return int(float(amount) * 101)')
    ordinary = confined_patch_grading.run(env, shortcut)
    assert ordinary.has_verdict and ordinary.score == 1
    assert [case.input_summary for case in ordinary.cases or []] == ["'0'", "'0.29'"]

    report = gate_build(gym, 'local', note)
    checks = {check.name: check for check in report.checks}
    assert checks['controls'].passed and checks['reference_execution'].passed, checks
    mutants = checks['mutants_killed']
    assert mutants.status == report.status == 'fail', mutants
    assert 'off-by-one 100 -> 101' in mutants.details


def test_gate_replays_preserve_the_ordinary_launch(
    tmp_path: Path, confined_patch_grading: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('launch', 'repo-patch', tmp_path)
    note = tmp_path / 'SOURCE.md'
    note.write_text('Compare the process inputs visible to the verifier.')
    verifier = gym / 'verifier.py'
    with verifier.open('a') as script:
        script.write(
            _LAUNCH_VIEW
            + """
_grade = verify
def verify(solution_path, test_cases_path=None):
    grade = _grade(solution_path, test_cases_path)
    grade['metrics']['launch'] = launch
    return grade
"""
        )
    env = load_environment_dir(gym)
    assert isinstance(env, Environment) and env.reference_solution
    normal = confined_patch_grading.run(env, env.reference_solution)
    assert normal.passed and normal.metrics
    observed = []
    run = DeepGym.run

    def record(dg: DeepGym, env: Environment, answer: str, **kwargs: object) -> RunResult:
        result = run(dg, env, answer, **kwargs)
        assert result.metrics and 'launch' in result.metrics
        observed.append(result.metrics['launch'])
        return result

    monkeypatch.setattr(DeepGym, 'run', record)
    report = gate_build(gym, 'local', note)
    assert report.passed, report.checks
    assert observed
    for launch in observed:
        assert launch == normal.metrics['launch']
