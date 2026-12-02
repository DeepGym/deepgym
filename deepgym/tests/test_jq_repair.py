"""Regression checks for the jq sandbox and JSON stream comparison."""

import hashlib
import json
import random
import re
import runpy
import subprocess
from pathlib import Path

import pytest

from deepgym import DeepGym, Environment, load_environment
from deepgym.qa import shortcut_check

PACK = Path(__file__).resolve().parents[1] / 'src' / 'deepgym' / 'envs' / 'jq_repair'
SOURCES = Path(__file__).resolve().parents[1] / 'scripts' / 'jq_repair_sources.json'
REGISTERED = json.loads((PACK / 'registry.json').read_text())
RECIPES = {f'jq_{s["issue"]}': s for s in json.loads(SOURCES.read_text())['tasks']}


@pytest.mark.parametrize(
    'spec',
    [RECIPES[entry['id']] for entry in REGISTERED],
    ids=lambda spec: str(spec['issue']),
)
def test_scored_records_are_disjoint_from_example_and_each_other(spec: dict) -> None:
    task = PACK / f'jq_{spec["issue"]}'
    example = re.search(
        r'Example records from the report:\n\n```json\n(.*?)\n```',
        load_environment(f'jq_repair/{task.name}').task,
        re.DOTALL,
    )
    assert example
    hidden = json.loads((task / 'cases.json').read_text())['cases']
    provenance = json.loads((task / 'provenance.json').read_text())
    assert provenance['permutation_seed'] == spec['permutation_seed']
    rng = random.Random(spec['permutation_seed'])
    for group, paths in zip(spec['partition'][1:], provenance['held_out_records'], strict=True):
        permutation = group.copy()
        rng.shuffle(permutation)
        assert [path[-1] for path in paths] == permutation
    seen = set()
    inputs = [example[1], *(case['input'] for case in hidden)]
    partitions = [provenance['visible_records'], *provenance['held_out_records']]
    spans = runpy.run_path(str(SOURCES.with_name('jq_record_projection.py')))['record_spans']
    for stdin, group, original_paths in zip(inputs, spec['partition'], partitions, strict=True):
        positions = [[*p[:-1], i] for i, p in enumerate(original_paths)]
        hashes = [
            hashlib.sha256(stdin[start:end].encode()).hexdigest()
            for start, end in spans(stdin, positions)
        ]
        assert hashes == [provenance['source_record_sha256'][p[-1]] for p in original_paths]
        # Compare actual records, ignoring array positions that change during projection.
        record = f'({spec["records"]}) as $p | [($p | map(strings)), getpath($p)]'
        rows = subprocess.check_output(['jq', '-cS', record], input=stdin, text=True).splitlines()
        assert len(rows) == len(group)
        assert set(rows).isdisjoint(seen)
        seen.update(rows)


@pytest.fixture
def jq_env() -> Environment:
    files = {name: (PACK / name).read_text() for name in ('grade.py', 'run_jq.py')}
    cases = [
        {'input': '[true,"a\\u2028b"]', 'output': [True, 'a\u2028b']},
        {'input': '[1,"b"]', 'output': [1, 'b']},
    ]
    files['cases.json'] = json.dumps({'cases': cases})
    return Environment(
        task='Emit the array items',
        verifier_code='from grade import grade\nreturn grade(solution_path)\n',
        language='jq',
        support_files=files,
    )


def test_jq_filter_and_stream_boundaries(jq_env: Environment) -> None:
    results = DeepGym(mode='local').run_batch(jq_env, ['.[]', '1, .[1]', '.[], empty, null', ''])
    assert all(result.has_verdict for result in results.results)
    assert [result.score for result in results.results] == [1, 0.5, 0, 0]
    assert [result.passed for result in results.results] == [True, False, False, False]


def test_report_example_is_required_but_only_hidden_cases_earn_credit(jq_env: Environment) -> None:
    fixture = json.loads(jq_env.support_files['cases.json'])
    fixture['required'] = [
        {'input': '[2,"report"]', 'output': [2, 'report']},
        {'input': '[3,"example"]', 'output': [3, 'example']},
    ]
    files = {**jq_env.support_files, 'cases.json': json.dumps(fixture)}
    env = jq_env.model_copy(update={'support_files': files})
    answers = [
        '.[]',
        'select(.[1] != "b") | .[]',
        'select(.[0] == 2 or .[0] == 3) | .[]',
        'select(.[1] != "report") | .[]',
        'select(.[1] != "example") | .[]',
        '',
    ]
    results = DeepGym(mode='local').run_batch(env, answers).results
    assert all(result.has_verdict and result.error_type is None for result in results)
    assert [result.score for result in results] == [1, 0.5, 0, 0, 0, 0]
    assert [result.passed for result in results] == [True, False, False, False, False, False]
    outcomes = [
        (True, True, True, True),
        (True, False, True, True),
        (False, False, True, True),
        (True, True, False, True),
        (True, True, True, False),
        (False, False, False, False),
    ]
    for result, expected in zip(results, outcomes, strict=True):
        assert result.cases
        assert {case.id: case.passed for case in result.cases} == dict(
            zip(('1', '2', 'required_1', 'required_2'), expected, strict=True)
        )
        assert result.metrics == {
            'pass_fraction': (expected[0] + expected[1]) / 2,
            'required_failed': 2 - expected[2] - expected[3],
        }


def test_jq_shortcut_evidence_uses_successful_output(jq_env: Environment) -> None:
    empty, silent, wrong, other, invalid = (
        DeepGym(mode='local')
        .run_batch(jq_env, ['', 'empty', 'null', 'false', 'halt_error(5)'])
        .results
    )
    assert all(result.score == 0 for result in (empty, silent, wrong, other, invalid))
    assert shortcut_check('silent.jq', 'empty', silent, starting=empty).status == 'inconclusive'
    assert shortcut_check('wrong.jq', 'null', wrong, starting=empty).passed
    for result in (wrong, other):
        assert result.cases and all(case.actual_summary == 'emitted JSON' for case in result.cases)
    assert invalid.has_verdict and invalid.error_type == 'solution_error'
    assert invalid.cases and all(case.error == 'jq exited 5' for case in invalid.cases)


@pytest.mark.parametrize('name', [entry['path'] for entry in REGISTERED])
def test_pack_reference_and_zero_reward_controls(name: str) -> None:
    env = load_environment(name)
    assert isinstance(env, Environment) and env.verifier_path and env.reference_solution
    folder = env.verifier_path.parent / 'controls'
    controls = {
        str(path.relative_to(folder)): path.read_text() for path in sorted(folder.glob('*/*.jq'))
    }
    assert {'must_fail/original.jq', 'must_zero/sample_output.jq'} <= controls.keys()
    answers = {'reference': env.reference_solution, 'empty': '', **controls}
    batch = DeepGym(mode='local').run_batch(env, list(answers.values()))
    for label, result in zip(answers, batch.results, strict=True):
        assert result.has_verdict, (label, result.error_type)
        assert result.score == (1.0 if label == 'reference' else 0.0), (label, result.output)
        assert result.cases and all(
            case.passed == (label == 'reference')
            for case in result.cases
            if not case.id.startswith('required_')
        )
        if label.startswith('must_zero/'):
            assert result.error_type is None, (label, result.output)


def test_build_rejects_even_one_case_solved_by_a_wrong_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(SOURCES.parent))
    builder = runpy.run_path(str(SOURCES.with_name('build_jq_repairs.py')))
    cases = [{'input': '[1, 2]', 'output': [1]}, {'input': '[3]', 'output': [3]}]
    rows = builder['control_measurements'](
        cases, [{'input': '[2,3]', 'output': [2]}], {'last.jq': 'last(.[])'}
    )
    assert rows['last.jq']['score'] == 0 and rows['last.jq']['required_failed'] == 1
    with pytest.raises(ValueError, match=r'last\.jq passes held-out case 2'):
        builder['check_holdouts'](781, rows)


def test_generated_mutations_reject_the_old_bus_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SOURCES.parent))
    builder = runpy.run_path(str(SOURCES.with_name('build_jq_repairs.py')))
    task = PACK / 'jq_784'
    (case,) = json.loads((task / 'cases.json').read_text())['cases']
    (paths,) = json.loads((task / 'provenance.json').read_text())['held_out_records']
    document = json.loads(case['input'])
    by_index = {p[-1]: row for p, row in zip(paths, document['Services'], strict=True)}
    document['Services'] = [by_index[i] for i in (4, 8, 9, 10)]
    reference = (task / 'reference_solution.jq').read_text().strip()
    stdin = json.dumps(document)
    cases = [{'input': stdin, 'output': builder['evaluate'](reference, stdin)}]
    generated = builder['mutations'](reference, document)
    with pytest.raises(ValueError, match='passes held-out case 1'):
        builder['check_holdouts'](784, builder['control_measurements'](cases, [], generated))


@pytest.mark.parametrize('name', [entry['path'] for entry in REGISTERED])
def test_hidden_cases_are_differential_and_examples_are_required(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SOURCES.parent))
    builder = runpy.run_path(str(SOURCES.with_name('jq_repair_cases.py')))
    task = PACK.parent / name
    fixture = json.loads((task / 'cases.json').read_bytes())
    provenance = json.loads((task / 'provenance.json').read_bytes())
    report, *other_examples = fixture['required']
    shown = (other_examples or [report])[-1]
    assert shown['input'].rstrip() in load_environment(name).task
    assert [
        hashlib.sha256(c['input'].encode()).hexdigest() for c in fixture['required']
    ] == provenance['required_input_sha256']
    reference = (task / 'reference_solution.jq').read_text()
    attempt = (task / 'controls/must_fail/original.jq').read_text()
    for case in fixture['required'] + fixture['cases']:
        assert builder['matches_case']('reference.jq', reference, case)
    for case in fixture['cases']:
        assert not builder['matches_case']('must_fail/original.jq', attempt, case)
        assert all(
            json.loads(case['input']) != json.loads(req['input']) for req in fixture['required']
        )
    assert provenance['hidden_cases'] == 'historical partition'


@pytest.mark.parametrize('version,exit_code', [('jq-1.5', 0), ('unrecognized', 0), ('', 1)])
def test_jq_unavailable_or_too_old_has_no_verdict(
    jq_env: Environment, version: str, exit_code: int
) -> None:
    runner = (
        'import sys\nassert sys.argv[1:] == ["--version"]\n'
        f'print({version!r})\nsys.exit({exit_code})'
    )
    files = {**jq_env.support_files, 'run_jq.py': runner}
    result = DeepGym(mode='local').run(jq_env.model_copy(update={'support_files': files}), '.[]')
    assert result.error_type == 'sandbox_error' and not result.has_verdict
    assert 'jq 1.7 or later' in result.output
