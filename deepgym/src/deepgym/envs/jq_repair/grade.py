"""Run the submitted filter in the solution sandbox and check its JSON output stream."""

import json
import re
import shutil
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from deepgym_solution import LaunchError, run_solution, solution_source


def _number(value: str) -> tuple[Decimal]:
    # JSON numbers compare by value, but unlike Python integers they never equal booleans.
    return (Decimal(value),)


def grade(solution_path: str) -> dict:
    fixture = json.loads(
        Path(__file__).with_name('cases.json').read_text(encoding='utf-8'),
        parse_int=_number,
        parse_float=_number,
    )
    hidden = fixture['cases']
    if not hidden:
        raise ValueError('jq task has no cases')
    inputs = {str(index): case for index, case in enumerate(hidden, start=1)}
    required = {
        f'required_{index}': case for index, case in enumerate(fixture.get('required', []), start=1)
    }
    inputs.update(required)
    cases = []
    execution_failed = False
    with TemporaryDirectory() as work:
        runner = shutil.copyfile(Path(__file__).with_name('run_jq.py'), Path(work) / 'run_jq.py')
        version = run_solution(str(runner), ['--version'], cwd=work)
        release = re.fullmatch(r'jq-(\d+)\.(\d+)(?:\.\d+)?(?:[-+][\w.-]+)?', version.stdout.strip())
        if version.returncode or release is None or tuple(map(int, release.groups())) < (1, 7):
            found = version.stdout.strip() or 'unavailable'
            raise LaunchError(f'jq 1.7 or later required in the solution sandbox (found {found})')
        nonempty = bool(solution_source(solution_path).strip())
        for case_id, case in inputs.items():
            error = 'empty filter'
            observed = ''
            if nonempty:
                result = run_solution(
                    str(runner),
                    ['-c', '-L', '.', '-f', solution_path],
                    cwd=work,
                    input=case['input'],
                )
                if result.returncode:
                    execution_failed = True
                    error = f'jq exited {result.returncode}'
                else:
                    output = [
                        json.loads(line, parse_int=_number, parse_float=_number)
                        for line in result.stdout.split('\n')
                        if line
                    ]
                    error = '' if output == case['output'] else 'JSON output stream differs'
                    if output:
                        observed = 'emitted JSON'
            cases.append(
                {
                    'id': case_id,
                    'passed': not error,
                    'error': error or None,
                    'actual_summary': observed,
                }
            )
    passed = sum(case['passed'] for case in cases if case['id'] not in required)
    fraction = passed / len(hidden)
    required_failed = sum(not case['passed'] for case in cases if case['id'] in required)
    details = f'{passed}/{len(hidden)} cases passed'
    metrics = {'pass_fraction': fraction}
    if required:
        details = f'{passed}/{len(hidden)} hidden passed, {required_failed} required failed'
        metrics['required_failed'] = required_failed
    score = 0.0 if required_failed else fraction
    return {
        'score': score,
        'passed': score == 1.0,
        'details': details,
        'cases': cases,
        'metrics': metrics,
        'error_type': 'solution_error' if execution_failed else None,
    }
