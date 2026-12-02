"""Build jq fixtures and measure required examples and held-out report records."""

import hashlib
import json
import random
import subprocess

from jq_record_projection import project_array, record_spans


def pretty(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + '\n'


def evaluate(program: str, stdin: str) -> list:
    # Build inputs are pinned references and reviewed pack controls.
    proc = subprocess.run(
        ['jq', '-c', '-L', '.', '--', program],
        input=stdin,
        capture_output=True,
        text=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.split('\n') if line]


def matches_case(name: str, program: str, case: dict) -> bool:
    try:
        output = evaluate(program, case['input'])
    except subprocess.CalledProcessError as exc:
        if (name == 'must_fail/original.jq' and exc.returncode in (3, 5)) or (
            name.startswith('generated/') and exc.returncode == 5
        ):
            return False
        raise
    return evaluate('.[0] == .[1]', pretty([output, case['output']])) == [True]


def control_measurements(cases: list[dict], required: list[dict], controls: dict[str, str]) -> dict:
    """Replay every program; a failed prerequisite vetoes even a correct hidden answer."""
    rows = {}
    for name, program in controls.items():
        hidden = [i for i, case in enumerate(cases, 1) if matches_case(name, program, case)]
        failed = sum(not matches_case(name, program, case) for case in required)
        rows[name] = {
            'hidden_passed': hidden,
            'required_failed': failed,
            'score': 0.0 if failed else len(hidden) / len(cases),
        }
    return rows


def check_holdouts(number: int, measurements: dict) -> None:
    """Even a control that fails the required example cannot pass a hidden case."""
    for name, row in measurements.items():
        if row['hidden_passed']:
            raise ValueError(f'#{number}: {name} passes held-out case {row["hidden_passed"][0]}')


def case_plan(
    spec: dict, source: str, paths: list, reference: str, full_output: list
) -> tuple[list, list, dict]:
    required = [{'input': source, 'output': full_output}]

    public, *held_out = spec['partition']
    if not public or not held_out or not all(held_out):
        raise ValueError('need a visible example and at least one held-out case')
    if sorted(i for group in spec['partition'] for i in group) != list(range(len(paths))):
        raise ValueError('record partitions overlap or omit source records')
    seed = spec['permutation_seed']
    rng = random.Random(seed)
    held_out = [group.copy() for group in held_out]
    for group in held_out:
        rng.shuffle(group)
    example = project_array(source, paths, public)
    required.append({'input': example, 'output': evaluate(reference, example)})
    cases = []
    for group in held_out:
        stdin = project_array(source, paths, group)
        cases.append({'input': stdin, 'output': evaluate(reference, stdin)})
    return (
        required,
        cases,
        {
            'hidden_cases': 'historical partition',
            'visible_records': [paths[i] for i in public],
            'held_out_records': [[paths[i] for i in group] for group in held_out],
            'permutation_seed': seed,
            'source_record_sha256': [
                hashlib.sha256(source[a:b].encode()).hexdigest()
                for a, b in record_spans(source, paths)
            ],
        },
    )
