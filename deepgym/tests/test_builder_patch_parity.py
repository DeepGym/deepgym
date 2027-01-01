"""Repo-patch QA must reject a grader that gives ordinary runs too few cases."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import gate_build
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment, RunResult
from deepgym.registry import load_environment_dir
from tests.test_qa_mutants import needs_sandbox

_LAUNCH_VIEW = """
from hashlib import sha256
from pathlib import Path
import sys

_PER_RUN = {
    f'DEEPGYM_{name}'
    for name in ('CONSULTED', 'BEGAN', 'DEADLINE', 'FIRST', 'STDOUT', 'STDERR', 'WITNESS')
}
_root = Path(__file__).parent.parent
def relative(value):
    return value.replace(str(_root), '<run>')

launch = {
    'env': {
        key: '<per run>' if key in _PER_RUN else relative(value)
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


def test_gate_rejects_probe_dependent_cases(tmp_path: Path, local_dg: DeepGym) -> None:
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
    ordinary = local_dg.run(env, shortcut)
    assert ordinary.has_verdict and ordinary.score == 1
    assert [case.input_summary for case in ordinary.cases or []] == ["'0'", "'0.29'"]

    report = gate_build(gym, 'local', note)
    checks = {check.name: check for check in report.checks}
    assert checks['controls'].passed and checks['reference_execution'].passed, checks
    mutants = checks['mutants_killed']
    assert mutants.status == report.status == 'fail', mutants
    assert 'off-by-one 100 -> 101' in mutants.details


@needs_sandbox
@pytest.mark.parametrize('one_judge', [True, False], ids=['one-judge', 'local'])
def test_gate_replays_preserve_the_ordinary_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_judge: bool
) -> None:
    """What a verifier sees of its own start in the gate, beside an ordinary run."""
    client = DeepGym(mode='local', confine_local_judge=one_judge)
    monkeypatch.setattr('deepgym.factory.builder_gate.DeepGym', lambda *, mode: client)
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
    normal = client.run(env, env.reference_solution)
    assert normal.passed and normal.metrics
    observed = []
    run = DeepGym.run

    def record(dg: DeepGym, env: Environment, answer: str, **kwargs: object) -> RunResult:
        result = run(dg, env, answer, **kwargs)
        if env.verifier_path is None:  # the answer that looks around, with a verifier of its own
            return result
        assert result.metrics and 'launch' in result.metrics
        observed.append((dg is client, result.metrics['launch']))
        return result

    monkeypatch.setattr(DeepGym, 'run', record)
    report = gate_build(gym, 'local', note)
    assert report.passed, report.checks
    assert {ordinary for ordinary, _ in observed} == ({True} if one_judge else {True, False})
    for ordinary, launch in observed:
        assert (launch == normal.metrics['launch']) == ordinary
