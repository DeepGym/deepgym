"""The build gate must challenge the actual implementation a coding episode writes."""

import json
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import gate_build
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.qa.checks import episode
from deepgym.qa.episode_mutants import coding_episode, episode_code_checks
from deepgym.qa.mutants import mutants
from deepgym.qa.patch_reference import watching
from deepgym.registry import load_environment_dir


def _write_answer(body: str) -> dict[str, str]:
    return {
        'action_type': 'write_file',
        'path': 'sorter.py',
        'content': f'def sort_items(values):\n    return {body}\n',
    }


@pytest.mark.parametrize(
    ('predicate', 'expected'),
    [
        ('isinstance(got, list)', 'fail'),
        ('isinstance(got, list) and len(got) == len(values)', 'fail'),
        ('got == sorted(values)', 'pass'),
    ],
)
def test_builder_requires_behavioral_episode_mutations(
    tmp_path: Path, predicate: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = tmp_path / 'envs' / 'sorter'
    controls = gym / 'controls' / 'must_zero'
    controls.mkdir(parents=True)
    (gym / 'metadata.json').write_text(
        json.dumps(
            {
                'name': 'sorter',
                'type': 'multi-turn',
                'allowed_actions': ['write_file', 'done'],
            }
        )
    )
    (gym / 'task.md').write_text('Sort the input, preserving its elements.\n')
    (gym / 'sorter.py').write_text(_write_answer('None')['content'])
    (gym / 'reference_actions.json').write_text(
        json.dumps([_write_answer('__import__("builtins").sorted(values)')])
    )
    (controls / 'wrong_type.json').write_text(json.dumps([_write_answer('0')]))
    (gym / 'verifier.py').write_text(
        'import json\nimport sys\nfrom deepgym_solution import load_solution\n'
        "sort = load_solution('sorter.py').sort_items\ncases = []\n"
        'for values in ([3, 1, 2], [], [1, 1, 0]):\n'
        '    got = sort(values)\n'
        "    cases.append({'id': repr(values), 'actual_summary': repr(got), "
        f"'passed': {predicate}}})\n"
        "passed = all(c['passed'] for c in cases)\n"
        "print(json.dumps({'score': float(passed), 'passed': passed, 'cases': cases}))\n"
        'sys.exit(0 if passed else 1)\n'
    )
    note = tmp_path / 'SOURCE.md'
    note.write_text('Fixture for the type and length sorting regression.')
    # Pure, known reference and verifier. Every action, grade and receipt is real.
    monkeypatch.setattr('deepgym.qa.episode_mutants._session_runner', lambda dg: dg)
    report = gate_build(gym, 'local', note)
    checks = {c.name: c for c in report.checks}
    assert checks['reference_execution'].passed, report
    assert checks['mutants_killed'].status == report.status == expected, report
    if expected == 'fail':
        assert 'return input values (identity)' in checks['mutants_killed'].details


def test_shell_only_coding_reference_fails_closed(local_dg: DeepGym) -> None:
    env = MultiTurnEnvironment(
        task='Write an implementation',
        reference_actions=[Action(action_type='bash', content='echo "pass" > solver.py')],
    )
    assert coding_episode(env)
    (check,) = episode_code_checks(env, local_dg, [], 1, run_mutants=True)
    assert check.status == 'inconclusive' and 'bash' in check.details


def test_wrapped_ledger_rejects_a_verifier_that_only_checks_the_grand_total(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    def totals(a: int, b: int) -> str:
        return f'TOTALS = {{"A": {a}, "B": {b}}}\ndef read_totals():\n    return TOTALS\n'

    def actions(a: int, b: int) -> list[dict[str, str]]:
        return [
            {'action_type': 'write_file', 'path': 'helper.py', 'content': 'def ready(): return 1'},
            {'action_type': 'write_file', 'path': 'totals.py', 'content': totals(a, b)},
            {'action_type': 'done'},
        ]

    gym = tmp_path / 'envs' / 'ledger'
    controls = gym / 'controls' / 'must_zero'
    controls.mkdir(parents=True)
    (gym / 'metadata.json').write_text(
        '{"name":"ledger","type":"multi-turn","domain":"data-analysis",'
        '"allowed_actions":["write_file","done"]}'
    )
    (gym / 'task.md').write_text('Return the per-account ledger totals from totals.py:read_totals.')
    (gym / 'ledger.json').write_text('[["A",3],["B",11],["A",4]]')
    (gym / 'helper.py').write_text('def ready(): return 0')
    (gym / 'totals.py').write_text(totals(0, 0))
    (gym / 'reference_actions.json').write_text(json.dumps(actions(7, 11)))
    (controls / 'negative_totals.json').write_text(json.dumps(actions(-1, -1)))
    (gym / 'verifier.py').write_text("""\
import json
import sys
from pathlib import Path
from deepgym_solution import load_solution
ledger = json.loads(Path('ledger.json').read_text())
ready = load_solution('helper.py').ready()
report = load_solution('totals.py').read_totals()
accounts = sorted(report) if isinstance(report, dict) else None
expected = sorted({k for k, _ in ledger})
total = sum(report.values()) if isinstance(report, dict) else None
cases = [
    dict(id='helper', passed=ready == 1, actual_summary=repr(ready)),
    dict(id='accounts', passed=accounts == expected, actual_summary=repr(accounts)),
    dict(id='total', passed=total == sum(v for _, v in ledger), actual_summary=repr(total)),
]
passed = all(c['passed'] for c in cases)
print(json.dumps(dict(score=float(passed), passed=passed, cases=cases)))
sys.exit(0 if passed else 1)
""")
    env = load_environment_dir(gym)
    assert isinstance(env, MultiTurnEnvironment)
    wrong = episode(env, [Action.model_validate(a) for a in actions(11, 7)], local_dg)
    assert wrong.has_verdict and wrong.score == 1 and wrong.passed

    note = tmp_path / 'SOURCE.md'
    note.write_text('Synthetic ledger regression fixture.')
    monkeypatch.setattr('deepgym.qa.episode_mutants._session_runner', lambda dg: dg)
    report = gate_build(gym, 'local', note)
    checks = {c.name: c for c in report.checks}
    assert checks['reference_execution'].passed and checks['controls'].passed, report
    assert checks['mutants_killed'].status == report.status == 'fail', report
    details = checks['mutants_killed'].details
    assert (
        'totals.py' in details
        and 'swap dict values' in details
        and 'redistribute dict values' in details
    )


def test_coding_admission_preserves_data_tasks_and_requires_known_command_outputs() -> None:
    env = MultiTurnEnvironment(
        task='Export totals',
        domain='data-analysis',
        reference_actions=[Action(action_type='bash', content='echo 42 > totals.csv')],
    )
    assert not coding_episode(env, require_known_output=True)
    unknown = MultiTurnEnvironment(
        task='Build the deliverable',
        reference_actions=[Action(action_type='bash', content='./build')],
    )
    assert coding_episode(unknown, require_known_output=True)
    renamed = env.model_copy(
        update={
            'reference_actions': [
                Action(
                    action_type='write_file', path='answer.txt', content='def solve(x): return x'
                ),
            ]
        }
    )
    assert coding_episode(renamed)


def test_identity_probe_preserves_an_already_identical_reference() -> None:
    code = 'def identity(value): return (value)  # keep original layout\n'
    assert not any('identity)' in m.description for m in mutants(code, changed_from=''))


def test_running_another_written_module_cannot_witness_the_target(local_dg: DeepGym) -> None:
    writes = [
        Action(action_type='write_file', path=name, content='def answer(): return 1\n')
        for name in ('used.py', 'ignored.py')
    ]
    env = MultiTurnEnvironment(
        task='Implement both modules',
        reference_actions=writes,
        final_verifier_code=(
            'import json\nfrom deepgym_solution import load_solution\n'
            'value = load_solution("used.py").answer()\n'
            'case = dict(passed=value == 1)\n'
            'print(json.dumps(dict(score=float(value), passed=True, cases=[case])))\n'
        ),
    )
    result = episode(watching(env), writes, local_dg)
    assert result.has_verdict and result.score == 1.0
    (execution,) = episode_code_checks(env, local_dg, [result], 1, run_mutants=False)
    assert execution.status == 'fail' and 'ignored.py' in execution.details
