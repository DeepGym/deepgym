"""Native repo-patch mutants exercise the fixed implementation through the real grader."""

import json
from difflib import unified_diff
from pathlib import Path
from uuid import uuid4

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import CaseResult, Environment, RunResult
from deepgym.qa.mutants import MAX_MUTANTS, mutants
from deepgym.qa.patch_mutants import patch_mutants, patch_mutation_check
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch, file_witness_id
from tests.test_qa_mutants import needs_sandbox


def test_native_mutants_change_one_implementation_and_keep_the_other_fixes() -> None:
    files = {'a.py': '# initial\n', 'b.py': 'def untouched(x):\n    return x + 9\n'}
    fixed = {
        'a.py': 'def f(x: int) -> int:\n    if x < 0:\n        return 0\n    return x + 1\n',
        'b.py': files['b.py'] + '\ndef g(x):\n    return x * 2\n',
    }
    reference = ''.join(
        part
        for name, source in fixed.items()
        for part in unified_diff(
            files[name].splitlines(True), source.splitlines(True), f'a/{name}', f'b/{name}'
        )
    )
    batch = patch_mutants(reference, files)
    assert not batch.unsupported
    assert set(batch.controls) == {m.path for m in batch.mutants} == {'a.py', 'b.py'}
    descriptions = '\n'.join(m.description for m in batch.mutants)
    edits = ('off-by-one', 'Add -> Sub', 'Mult -> Add', '< -> <=', 'return x + 1 ->', 'dropped')
    for edit in edits:
        assert edit in descriptions
    for mutant in batch.mutants:
        result = apply_patch(mutant.source, files)
        canonical = apply_patch(batch.controls[mutant.path], files)
        assert result[mutant.path] != canonical[mutant.path]
        assert all(result[name] == source for name, source in fixed.items() if name != mutant.path)
        assert 'return x + 9' in result['b.py']


def test_large_implementation_with_an_author_pragma_still_checks_all_constants() -> None:
    values = list(range(MAX_MUTANTS + 1))
    source = f'values = {values}  # pragma: no mutate\n'
    found = mutants(source, changed_from='')
    singles = [m for m in found if 'off-by-one' in m.description]
    assert len(singles) == len(values) * 2
    assert len({m.source for m in found}) == len(found)


@pytest.mark.parametrize('options', [{}, {'changed_from': ''}])
def test_container_mutants_preserve_source_and_transfer_values(options: dict[str, str]) -> None:
    source = 'ledger = {"é": -3,  "B": 7.5}\r\nlabels = ["first", unknown, "last"]\r\n'
    changes = mutants(source, **options)
    assert {m.source for m in changes if 'swap' in m.description} == {
        source.replace('-3,  "B": 7.5', '7.5,  "B": -3'),
        source.replace('["first", unknown, "last"]', '["last", unknown, "first"]'),
    }
    assert {m.source for m in changes if 'redistribute' in m.description} == {
        source.replace('-3,  "B": 7.5', '-2,  "B": 6.5'),
        source.replace('-3,  "B": 7.5', '-4,  "B": 8.5'),
    }
    numeric_list = 'table = [4, 4]\n'
    pairs = [m for m in mutants(numeric_list, **options) if 'redistribute' in m.description]
    assert {m.source for m in pairs} == {'table = [5, 3]\n', 'table = [3, 5]\n'}


def test_native_mutants_preserve_the_reference_bytes_outside_each_edit() -> None:
    fixed = (
        '# keep the source layout\r\n\r\n'
        'def f(é):\r\n'
        '\tif (é  # < is the operator\r\n'
        '\t    <  3):\r\n'
        '\t\treturn "non"\r\n'
        '\treturn[é]  # keep the missing final newline'
    )
    files = {'f.py': fixed.replace('<  3', '<  4')}
    reference = '--- a/f.py\n+++ b/f.py\n@@ -5 +5 @@\n-\t    <  4):\n+\t    <  3):\n'
    batch = patch_mutants(reference, files)
    assert batch.controls == {'f.py': reference}
    sources = {apply_patch(m.source, files)['f.py'] for m in batch.mutants}
    assert sources == {
        fixed.replace('\tif (é', '\treturn é\r\n\tif (é'),
        fixed.replace('<  3', '<=  3'),
        fixed.replace('<  3', '<  4'),
        fixed.replace('<  3', '<  2'),
        fixed.replace('"non"', '""'),
        fixed.replace('return[é]', 'return[]'),
        fixed.replace('(é  #', '(not (é  #').replace('<  3):', '<  3)):'),
        fixed.replace('if (é  # < is the operator\r\n\t    <  3):\r\n\t\treturn "non"', 'pass'),
    }
    for source in sources:
        compile(source, 'f.py', 'exec')


def test_fixed_implementation_mutations_target_values_and_leave_annotations_alone() -> None:
    code = (
        "def f(x: Literal[42]) -> str:\n    if x == 2.5:\n        return 'match'\n    return ''\n"
    )
    changes = mutants(code, changed_from='')
    assert all('Literal[42]' in item.source for item in changes)
    for fragment in ('x != 2.5', 'x == 0.0', "return 'x'"):
        assert any(fragment in item.source for item in changes)


def test_existing_expression_in_another_spelling_is_not_a_mutant() -> None:
    source = (
        'def f(items: list[int]) -> int:\n'
        '    return min( len(items), 1 ) if items else min(len(items), 1)\n'
    )
    descriptions = [m.description for m in mutants(source, changed_from='')]
    assert not any('swapped' in text for text in descriptions)
    single = 'def f(items: list[int]) -> int: return min( len(items), 1 )\n'
    assert not any(
        m.description.endswith('-> min(len(items), 1)') for m in mutants(single, changed_from='')
    )


@pytest.mark.parametrize('weak', [False, True], ids=['stock', 'two-input-verifier'])
@needs_sandbox
def test_patch_mutation_check_exercises_the_real_stock_verifier(
    tmp_path: Path, local_dg: DeepGym, weak: bool
) -> None:
    folder = scaffold('repo', 'repo-patch', tmp_path)
    if weak:
        (folder / 'variants.py').write_text(
            "def generate(seed, count):\n    return ['0', '0.29']\n"
        )
    check = patch_mutation_check(load_environment_dir(folder), local_dg)
    if weak:
        assert check.status == 'fail', check.details
        assert 'verifier too weak' in check.details and 'off-by-one 100 -> 101' in check.details
    else:
        assert check.passed, check.details


@needs_sandbox
def test_patch_mutants_take_no_equivalent_marks(tmp_path: Path, local_dg: DeepGym) -> None:
    folder = scaffold('repo', 'repo-patch', tmp_path)
    (folder / 'variants.py').write_text("def generate(seed, count):\n    return ['0', '0.29']\n")
    env = load_environment_dir(folder)
    batch = patch_mutants(env.reference_solution or '', env.patch_files)
    marks = {mutant.id: 'marked' for mutant in batch.mutants}
    (folder / 'equivalent_mutants.json').write_text(json.dumps(marks))
    check = patch_mutation_check(load_environment_dir(folder), local_dg)
    assert check.status == 'fail' and 'verifier too weak' in check.details, check.details


@pytest.mark.parametrize(
    ('scenario', 'expected', 'reason'),
    [
        ('patch_apply_failed', 'inconclusive', 'patch_apply_failed'),
        ('timeout', 'inconclusive', 'timeout'),
        ('truncated', 'inconclusive', 'truncated=True'),
        ('fabricated-control', 'inconclusive', 'reference control did not execute'),
        ('fabricated-cases', 'inconclusive', 'did not execute'),
        ('no-cases', 'inconclusive', 'no graded cases'),
        ('partial-pass', 'pass', 'native patch mutants killed'),
        ('crashes-in-a-case', 'pass', 'native patch mutants killed'),
        ('hangs-in-a-case', 'pass', 'native patch mutants killed'),
        # No case shows that the verifier ran it: it may have broken itself.
        ('crashes-in-every-case', 'inconclusive', 'error_type=solution_error'),
        ('error-of-no-case', 'inconclusive', 'error_type=solution_error'),
        ('unwitnessed-survivor', 'fail', 'verifier too weak'),
        ('judged-error-survivor', 'fail', 'verifier too weak'),
        ('inconsistent-survivor', 'fail', 'inconsistent with its cases'),
    ],
)
def test_only_a_witnessed_graded_mutant_counts_as_a_kill(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    expected: str,
    reason: str,
) -> None:
    folder = scaffold('repo', 'repo-patch', tmp_path)
    env = load_environment_dir(folder)
    assert isinstance(env, Environment) and env.reference_solution
    batch = patch_mutants(env.reference_solution, env.support_files)
    tokens: list[str] = []

    def replay(env: Environment, answer: str) -> RunResult:
        nonce = uuid4().hex
        tokens.append(nonce)
        fixed = apply_patch(answer, env.support_files)
        identity = file_witness_id('amounts.py', fixed['amounts.py'].encode())
        control = answer in batch.controls.values()
        survivor = scenario.endswith('-survivor')
        score = 1.0 if control or survivor else 0.5 if scenario == 'partial-pass' else 0.0
        missing_witness = ('fabricated-cases', 'unwitnessed-survivor', 'judged-error-survivor')
        witness = scenario != 'fabricated-control' if control else scenario not in missing_witness
        passed_cases = [True, True] if control or survivor else [True, False]
        if not control and scenario == 'inconsistent-survivor':
            passed_cases = [True, False]
        if not control and scenario == 'crashes-in-every-case':
            passed_cases = [False, False]
        said = None
        if '-a-case' in scenario or '-every-case' in scenario:
            said = 'Traceback:\n  File "/home/jane/gym/verifier.py", line 7\nraised'
        error = None
        if not control:
            if scenario in ('patch_apply_failed', 'timeout'):
                error = scenario
            elif scenario == 'hangs-in-a-case':
                error = 'solution_timeout'
            elif scenario.startswith(('judged-error', 'crashes', 'error-of')):
                error = 'solution_error'
        result = RunResult(
            score=score,
            passed=score >= 0.5,
            output='',
            stderr=f'{nonce} {identity} call' if witness else '',
            sandbox_id='fixture',
            exit_code=0 if score else 1,
            execution_time_ms=0,
            error_type=error,
            truncated=not control and scenario == 'truncated',
            cases=(
                [
                    CaseResult(id=str(i), passed=p, error=None if p else said)
                    for i, p in enumerate(passed_cases)
                ]
                if control or scenario != 'no-cases'
                else None
            ),
        )

        result._execution_nonce = nonce
        return result

    monkeypatch.setattr('deepgym.qa.patch_mutants.mutation_runner', lambda dg, name, **kwargs: dg)
    monkeypatch.setattr(DeepGym, 'backend', property(lambda self: 'docker'))
    monkeypatch.setattr(local_dg, 'run', replay)
    check = patch_mutation_check(env, local_dg)
    attempts = len(batch.controls) + (0 if scenario == 'fabricated-control' else len(batch.mutants))
    assert len(tokens) == len(set(tokens)) == attempts
    assert check.status == expected and reason in check.details, check.details
    if scenario != 'fabricated-control':
        killed = len(batch.mutants) if expected == 'pass' else 0
        assert check.details.startswith(
            f'{killed}/{len(batch.mutants)} native patch mutants killed in docker mode'
        )
    # Whose error it was, the mutant's or the verifier's own, only a reader can tell.
    crashed = (
        f'mode, {len(batch.mutants)} by an error, first {batch.mutants[0].description} (raised)'
    )
    assert (crashed in check.details) == scenario.endswith('-in-a-case')


def test_unsupported_changed_file_is_reported() -> None:
    files = {'notice.txt': 'old\n'}
    reference = '--- a/notice.txt\n+++ b/notice.txt\n@@ -1 +1 @@\n-old\n+new\n'
    batch = patch_mutants(reference, files)
    assert not batch.mutants
    assert batch.unsupported == ('notice.txt: unsupported file type',)


def test_native_mutation_check_requires_process_teardown(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('amounts', 'repo-patch', tmp_path)
    monkeypatch.setattr('deepgym.qa.mutants.local_isolation_kind', lambda: 'none')
    monkeypatch.setattr(local_dg, 'run_batch', lambda *a, **kw: pytest.fail('mutant ran'))
    check = patch_mutation_check(load_environment_dir(gym), local_dg)
    assert check.status == 'inconclusive' and 'Neither works here' in check.details
