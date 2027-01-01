"""A repo-patch reference needs evidence from the executing judge on each replay."""

from pathlib import Path
from textwrap import indent

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import BatchResult, CaseResult, Environment, RunResult
from deepgym.qa.baselines import unchanged_patch
from deepgym.qa.patch_reference import (
    patch_execution_problem,
    patch_targets,
    reference_execution,
    watching,
)
from deepgym.qa.single_turn import single_turn_checks
from deepgym.registry import load_environment_dir

_LOAD = "module = load_files(files, 'amounts.py')"
_CALL = _LOAD + "\nactual = module.to_cents('0.29')"
_CASES = "return {'score': 1, 'cases': [{'id': 'case', 'passed': True}]}"
_EXIT = "return {'score': 1, 'metrics': {'tests_exit_code': 0}}"
_SCRIPT = """\
with tempfile.TemporaryDirectory() as work:
    Path(work, 'amounts.py').write_text(files['amounts.py'])
    driver = Path(work, 'test_driver.py')
    driver.write_text(TEST)
    code = run_solution(str(driver), cwd=work).returncode
    return {'score': float(code == 0), 'metrics': {'tests_exit_code': code}}
"""


@pytest.mark.parametrize(
    ('grade', 'expected'),
    [
        (_CASES, 'fail'),
        (_EXIT, 'fail'),
        (_LOAD + '\n' + _CASES, 'fail'),
        ("load_files(baseline, 'amounts.py').to_cents('0.29')\n" + _CASES, 'fail'),
        (_CALL + '\n' + _EXIT, 'fail'),
        (
            _CALL + "\nreturn {'score': 1, 'cases': [{'id': 'cents', 'passed': actual == 29}]}",
            'pass',
        ),
        (
            _SCRIPT.replace(
                'TEST', repr("from amounts import to_cents\nassert to_cents('0.29') == 29")
            ),
            'pass',
        ),
        (_SCRIPT.replace('TEST', repr('from amounts import to_cents')), 'fail'),
    ],
    ids=[
        'fabricated-cases',
        'fabricated-exit',
        'import-only',
        'unpatched',
        'invented-test-exit',
        'fixed-call',
        'real-test-driver',
        'empty-test-driver',
    ],
)
def test_native_reference_execution(
    tmp_path: Path, local_dg: DeepGym, grade: str, expected: str
) -> None:
    gym = scaffold('patch', 'repo-patch', tmp_path)
    (gym / 'verifier.py').write_text(
        'from deepgym_solution import apply_patch, load_files, run_solution, solution_source\n'
        'from pathlib import Path\nimport tempfile\n'
        'def verify(solution_path, test_cases_path=None):\n'
        "    baseline = {'amounts.py': Path(__file__).with_name('amounts.py').read_text()}\n"
        '    try:\n'
        '        files = apply_patch(solution_source(solution_path), baseline)\n'
        '    except ValueError:\n'
        "        return {'score': 0, 'error_type': 'patch_apply_failed'}\n" + indent(grade, '    ')
    )
    env = load_environment_dir(gym)
    assert isinstance(env, Environment)
    checks = {c.name: c for c in single_turn_checks(env, env.reference_solution, local_dg, 1)}
    assert checks['reference_passes'].passed, checks
    assert checks['reference_execution'].status == expected, checks


def test_every_reference_replay_needs_its_own_receipt() -> None:
    targets = {'file-id'}
    assert reference_execution([], targets, 0).status == 'inconclusive'
    first = RunResult(
        score=1,
        passed=True,
        output='',
        stderr='nonce file-id call',
        exit_code=0,
        execution_time_ms=1,
        sandbox_id='local',
        cases=[CaseResult(passed=True)],
    )
    first._execution_nonce = 'nonce'
    missing = first.model_copy(update={'stderr': ''})
    missing._execution_nonce = 'another'
    check = reference_execution([first, missing], targets, 2)
    assert check.status == 'fail' and 'run 2 did not execute' in check.details
    assert reference_execution([first], targets, 2).status == 'inconclusive'
    assert reference_execution([first, missing], targets, 1).status == 'inconclusive'
    assert reference_execution([first, first], targets, 2).status == 'inconclusive'
    errored = missing.model_copy(update={'error_type': 'runtime_error', 'exit_code': 2})
    assert reference_execution([first, errored], targets, 2).status == 'inconclusive'
    for fields in ({'error_type': 'solution_error'}, {'truncated': True}):
        invalid = first.model_copy(update=fields)
        assert reference_execution([invalid], targets, 1).status == 'inconclusive'


def test_native_script_witness_with_external_patch_application(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('patch', 'repo-patch', tmp_path)
    (gym / 'verifier.py').write_text(
        'import shutil, subprocess, tempfile\n'
        'from pathlib import Path\n'
        'from deepgym_solution import run_solution\n'
        'def verify(solution_path, test_cases_path=None):\n'
        '    with tempfile.TemporaryDirectory() as work:\n'
        "        shutil.copy(Path(__file__).with_name('amounts.py'), work)\n"
        "        subprocess.run(['git', 'apply', solution_path], cwd=work, check=True)\n"
        "        driver = Path(work, 'test_driver.py')\n"
        "        driver.write_text('from amounts import to_cents\\n'\n"
        '                          \'assert to_cents("0.29") == 29\')\n'
        '        code = run_solution(str(driver), cwd=work).returncode\n'
        "        return {'score': float(code == 0), 'passed': code == 0, "
        "'metrics': {'tests_exit_code': code}}\n"
    )
    env = load_environment_dir(gym)
    assert isinstance(env, Environment) and env.reference_solution
    result = local_dg.run(watching(env), env.reference_solution)
    assert result.has_verdict and result.passed
    assert patch_execution_problem(result, patch_targets(env, env.reference_solution)) is None


def test_native_gate_rejects_receipt_copied_from_first_reference_replay(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = load_environment_dir(scaffold('patch', 'repo-patch', tmp_path))
    assert isinstance(env, Environment) and env.reference_solution
    reference = env.reference_solution
    run_batch = local_dg.run_batch

    def replay(routed: Environment, answers: list[str]) -> BatchResult:
        batch = run_batch(routed, answers)
        if answers == [reference, reference]:
            first, second = batch.results
            second.stderr = first.stderr
        return batch

    monkeypatch.setattr(local_dg, 'run_batch', replay)
    checks = {c.name: c for c in single_turn_checks(env, reference, local_dg, reruns=1)}
    assert checks['reference_passes'].passed and checks['deterministic'].passed
    witness = checks['reference_execution']
    assert witness.status == 'fail' and 'run 2 did not execute' in witness.details


def test_direct_fixed_script_and_reverted_mutant_use_their_observed_exit(local_dg: DeepGym) -> None:
    before = 'raise SystemExit(1)\n'
    fix = (
        '--- a/check.py\n+++ b/check.py\n@@ -1 +1 @@\n-raise SystemExit(1)\n+raise SystemExit(0)\n'
    )
    env = Environment(
        task='exercise a top-level Python script',
        support_files={'check.py': before},
        verifier_code=(
            'from pathlib import Path\nimport tempfile\n'
            'from deepgym_solution import apply_patch, run_solution, solution_source\n'
            "baseline = {'check.py': Path(__file__).with_name('check.py').read_text()}\n"
            'files = apply_patch(solution_source(solution_path), baseline)\n'
            'with tempfile.TemporaryDirectory() as work:\n'
            "    script = Path(work, 'check.py')\n"
            "    script.write_text(files['check.py'])\n"
            '    code = run_solution(str(script), cwd=work).returncode\n'
            'metrics = {"tests_exit_code": code}\n'
            "return {'score': float(code == 0), 'passed': code == 0, 'metrics': metrics}\n"
        ),
    )
    target = patch_targets(env, fix, target='check.py')
    positive = local_dg.run(watching(env), fix)
    assert positive.has_verdict and positive.score == 1
    assert not positive.cases and patch_execution_problem(positive, target) is None
    revert = unchanged_patch(fix)
    mutant_target = patch_targets(env, revert, target='check.py')
    negative = local_dg.run(watching(env), revert)
    assert negative.has_verdict and negative.score == 0 and not negative.cases
    assert negative.metrics == {'tests_exit_code': 1}
    assert patch_execution_problem(negative, mutant_target, mutant=True) is None
    assert patch_execution_problem(negative, mutant_target)
    assert patch_execution_problem(negative, target, mutant=True)
    wrong = negative.model_copy(update={'metrics': {'tests_exit_code': 2}})
    assert patch_execution_problem(wrong, mutant_target, mutant=True)


def test_executing_another_fixed_file_cannot_kill_a_targeted_mutant(local_dg: DeepGym) -> None:
    files = {name: 'def answer(): return 0\n' for name in ('a.py', 'b.py')}
    patch = ''.join(
        f'--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n'
        '-def answer(): return 0\n+def answer(): return 1\n'
        for name in files
    )
    env = Environment(
        task='grade both files',
        support_files=files,
        verifier_code=(
            'from deepgym_solution import apply_patch, solution_source, load_files\n'
            f'fixed = apply_patch(solution_source(solution_path), {files!r})\n'
            "got = load_files(fixed, 'b.py').answer()\n"
            "return {'score': 0.5, 'cases': [{'passed': got == 1}, {'passed': False}]}\n"
        ),
    )
    for name in files:
        target = patch_targets(env, patch, target=name)
        result = local_dg.run(watching(env), patch)
        assert result.has_verdict and result.score == 0.5
        reason = patch_execution_problem(result, target, mutant=True)
        assert (reason is None) == (name == 'b.py'), reason


def test_lazily_imported_patch_is_witnessed_when_the_main_thread_calls_it(
    local_dg: DeepGym,
) -> None:
    files = {
        'helper.py': 'def answer(): return 0\n',
        'driver.py': (
            'from threading import Thread\n'
            'def run():\n'
            '    worker = Thread(target=__import__, args=("helper",))\n'
            '    worker.start()\n'
            '    worker.join()\n'
            '    from helper import answer\n'
            '    return answer()\n'
        ),
    }
    patch = (
        '--- a/helper.py\n+++ b/helper.py\n@@ -1 +1 @@\n'
        '-def answer(): return 0\n+def answer(): return 1\n'
    )
    env = Environment(
        task='Return the expected answer',
        support_files=files,
        verifier_code=(
            'from deepgym_solution import apply_patch, load_files, solution_source\n'
            f'fixed = apply_patch(solution_source(solution_path), {files!r})\n'
            "ok = load_files(fixed, 'driver.py').run() == 1\n"
            "return {'score': float(ok), 'passed': ok, 'cases': [{'passed': ok}]}\n"
        ),
    )
    result = local_dg.run(watching(env), patch)
    assert result.passed and patch_execution_problem(result, patch_targets(env, patch)) is None
