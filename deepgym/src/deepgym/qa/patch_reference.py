"""Bind native repo-patch reference replays to the fixed files they actually exercise."""

from collections.abc import Sequence

from deepgym.models import Environment, RunResult
from deepgym.qa.report import QACheck
from deepgym.solution_runtime import apply_patch, file_witness_id


def patch_targets(env: Environment, reference: str, target: str | None = None) -> set[str]:
    """Expected file identities, computed by QA without changing the verifier's inputs."""
    files = env.patch_files
    fixed = apply_patch(reference, files)
    if target is not None:
        return {file_witness_id(target, fixed[target].encode())}
    targets = {
        file_witness_id(name, source.encode())
        for name, source in fixed.items()
        if source != files[name]
    }
    if not targets:
        raise ValueError('The reference patch leaves its files unchanged')
    return targets


def patch_execution_problem(
    result: RunResult, targets: set[str], *, mutant: bool = False
) -> str | None:
    """Check the actual judge run's nonce, executed file identity and grading evidence."""
    called = False
    exits: set[str] = set()
    for line in result.stderr.splitlines():
        nonce, _, rest = line.partition(' ')
        identity, _, event = rest.partition(' ')
        if nonce != result._execution_nonce or identity not in targets:
            continue
        if event == 'call':
            called = True
        elif event.startswith('exit '):
            code = event.removeprefix('exit ')
            if code.isascii() and code.isdecimal():
                exits.add(code)
    if not called and not exits:
        return 'did not execute patched code through the judge runtime'
    if result.cases:
        return None
    code = (result.metrics or {}).get('tests_exit_code')
    if type(code) is int and (code > 0 if mutant else code == 0) and str(code) in exits:
        return None
    return 'reported no graded cases or matching observed test exit code'


def reference_execution(
    results: Sequence[RunResult], targets: set[str], expected_runs: int
) -> QACheck:
    """Require runtime execution and grading evidence on each reference run independently."""
    if len(results) != expected_runs:
        return QACheck(
            name='reference_execution',
            status='inconclusive',
            details=f'Expected {expected_runs} reference replays, received {len(results)}',
        )
    if not results:
        return QACheck(
            name='reference_execution', status='inconclusive', details='No reference ran'
        )
    missing = []
    unjudged = []
    tokens = [r._execution_nonce for r in results if r._execution_nonce is not None]
    if len(set(tokens)) != len(tokens):
        return QACheck(
            name='reference_execution',
            status='inconclusive',
            details='A reference nonce was reused',
        )
    for index, result in enumerate(results, 1):
        if not result.has_verdict or result.truncated or result.error_type:
            unjudged.append(str(index))
            continue
        if problem := patch_execution_problem(result, targets):
            missing.append(f'run {index} {problem}')
    if missing:
        return QACheck(name='reference_execution', status='fail', details='; '.join(missing))
    if unjudged:
        return QACheck(
            name='reference_execution',
            status='inconclusive',
            details='Unjudged, errored or truncated reference runs: ' + ', '.join(unjudged),
        )
    return QACheck(
        name='reference_execution',
        status='pass',
        details=f'Patched code executed with grading evidence on all {len(results)} reference runs',
    )
