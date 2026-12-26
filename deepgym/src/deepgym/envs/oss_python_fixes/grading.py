"""Score a patch by comparing isolated observations with upstream expectations.

The build classifies each case against the pre-fix and fixed sources. Fail-to-pass cases
fail before the fix and pass after it; every other case passes both. Fail-to-pass cases
marked required (the report's own inputs, whole upstream tests) must pass like
pass-to-pass cases. The score is the share of the other, hidden fail-to-pass cases
passed, and any required failure scores 0.
"""

import hashlib
import json
from collections.abc import Callable
from contextlib import nullcontext, suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from deepgym_solution import apply_patch, case_timeout, load_files, solution_source


def score_cases(results: list[dict], hidden: set[str]) -> dict:
    if not hidden or not hidden.issubset(row['id'] for row in results):
        raise ValueError('fixture has a missing hidden fail-to-pass case')
    passed_count = sum(row['passed'] for row in results)
    fixed = sum(row['passed'] for row in results if row['id'] in hidden)
    failed = [row['id'] for row in results if row['id'] not in hidden and not row['passed']]
    details = f'{fixed}/{len(hidden)} hidden fail-to-pass cases passed'
    if failed:
        details += '; required cases failed: ' + ', '.join(failed)
    return {
        'score': 0.0 if failed else fixed / len(hidden),
        'passed': passed_count == len(results),
        'metrics': {
            'pass_fraction': passed_count / len(results),
            'fail_to_pass': fixed / len(hidden),
            'required_failed': len(failed),
        },
        'details': details,
        'cases': results,
    }


def read_fixture() -> dict:
    fixture = json.loads(Path(__file__).with_name('fixture.json').read_text(encoding='utf-8'))
    fixture['files'] = {
        path: Path(__file__).with_name(name).read_bytes().decode('utf-8')
        for path, name in fixture['source_files'].items()
    }
    if expanded := fixture.get('extras'):
        pins = expanded['pins']
        installed = {}
        for pkg in pins:
            with suppress(PackageNotFoundError):
                installed[pkg] = version(pkg)
        if installed.keys() == pins.keys() and installed != pins:
            raise ValueError(
                f'Markdown extension versions differ: expected {pins}, got {installed}'
            )
        available = installed == pins
        fixture['profile'] = 'extras' if available else 'stdlib'
        if available:
            fixture['adapter'] = expanded['adapter']
            fixture['cases'].extend(expanded['cases'])
    return fixture


def grade(solution_path: str) -> dict:
    fixture = read_fixture()
    files = fixture['files']
    cases = fixture['cases']
    editable = {path: files[path] for path in fixture['editable']}
    try:
        changes = apply_patch(solution_source(solution_path), editable)
    except ValueError as exc:
        return {
            'score': 0.0,
            'passed': False,
            'details': str(exc),
            'error_type': 'patch_apply_failed',
        }

    files.update(changes)
    files['pack_observations.py'] = fixture['adapter']
    observe = load_files(files, 'pack_observations.py').observe
    result = grade_observations(cases, observe)
    if 'profile' in fixture:
        result['metrics']['upstream_profile'] = fixture['profile']
        result['metrics']['optional_cases_not_run'] = (
            0 if fixture['profile'] == 'extras' else len(fixture['extras']['cases'])
        )
    return result


def grade_observations(cases: list[dict], observe: Callable) -> dict:
    hidden = {c['id'] for c in cases if c.get('fail_to_pass') and not c.get('required')}
    results = []
    for index, case in enumerate(cases):
        result = {'id': case['id']}
        results.append(result)
        # A case that is slow even on a correct answer carries its own, longer limit.
        limit = case_timeout(case['timeout']) if 'timeout' in case else nullcontext()
        try:
            with limit:
                actual = observe(case['input'])
        except Exception as exc:
            result.update(passed=False, error=f'{type(exc).__name__}: {exc}')
            if isinstance(exc, TimeoutError) and case['id'] not in hidden:
                return ended_by(case['id'], results, cases[index + 1 :], hidden)
        else:
            # A digest identifies the observed output exactly without copying it into results.
            observed = json.dumps(actual, sort_keys=True, default=repr).encode()
            result['actual_summary'] = 'sha256:' + hashlib.sha256(observed).hexdigest()
            result['passed'] = type(actual) is type(case['expected']) and actual == case['expected']
            if not result['passed']:
                result['error'] = 'output differs from upstream'
    return score_cases(results, hidden)


def ended_by(late: str, results: list[dict], rest: list[dict], hidden: set[str]) -> dict:
    """End the run at the required case *late*, which ran out of time: the score is 0, whatever
    the *rest* would give. An answer that hangs there often hangs in many more cases, and each
    would wait out its limit."""
    not_run = [{'id': c['id'], 'passed': False, 'error': f'not run after {late}'} for c in rest]
    outcome = score_cases(results + not_run, hidden)
    outcome['details'] = (
        f'{late} ran out of time, so the score is 0. The {len(rest)} cases after it were not run.'
    )
    return outcome
