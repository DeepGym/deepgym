"""Bind reference replays to the code they run: a repo patch to the fixed files it exercises,
a plain answer to the judge runtime that ran it."""

from collections.abc import Sequence
from typing import TypeVar

from deepgym.models import Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.report import QACheck
from deepgym.solution_runtime import apply_patch, file_witness_id

_Env = TypeVar('_Env', Environment, MultiTurnEnvironment)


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


def witnessing(env: Environment) -> Environment:
    """A copy of *env* whose judge runtime reports each run of a plain answer."""
    return _asking(env, '1')


def watching(env: _Env) -> _Env:
    """A copy of *env* whose judge runtime reports each file of a patched tree, or of the agent's
    folder, of which it ran code."""
    if isinstance(env, Environment):
        return _asking(env, 'files')
    copy = env.model_copy()
    copy._watched = True
    return copy


def _asking(env: Environment, what: str) -> Environment:
    return env.model_copy(update={'env_vars': {**(env.env_vars or {}), 'DEEPGYM_WITNESS': what}})


def answer_targets(reference: str) -> set[str]:
    """The identity the judge runtime reports for a plain answer with the bytes of *reference*."""
    return {file_witness_id('solution.py', reference.encode())}


def _receipt_lines(result: RunResult) -> list[str]:
    """The lines the judge runtime wrote on stderr in *result* about code it ran."""
    if result._execution_nonce is None:
        return []
    mark = f'{result._execution_nonce} '
    return [line for line in result.stderr.splitlines() if line.startswith(mark)]


def stderr_without_receipts(result: RunResult) -> str:
    """What the judge printed on stderr in *result*, without the runtime's receipt lines."""
    receipts = set(_receipt_lines(result))
    if not receipts:
        return result.stderr
    return '\n'.join(line for line in result.stderr.splitlines() if line not in receipts)


def _receipts(result: RunResult, targets: set[str]) -> tuple[bool, set[str]]:
    """Read the judge run's receipts for *targets*: whether one was called, and script exits."""
    called = False
    exits: set[str] = set()
    for line in _receipt_lines(result):
        identity, _, event = line.partition(' ')[2].partition(' ')
        if identity not in targets:
            continue
        if event == 'call':
            called = True
        elif event.startswith('exit '):
            code = event.removeprefix('exit ')
            if code.isascii() and code.isdecimal():
                exits.add(code)
    return called, exits


def ran_target(result: RunResult, targets: set[str]) -> bool:
    """Whether the judge run behind *result* ran code with one of the identities *targets*."""
    return any(_receipts(result, targets))


UNMATCHED = (
    'the verifier ran code in the judge runtime that QA cannot match to the reference, '
    'such as a script of its own or a changed copy of the answer'
)
"""Why a plain answer's run is left unchecked. QA knows the answer by its bytes alone."""

COPIED = (
    'the verifier ran code with the contents of the reference when the answer was empty or '
    'a stub too, such as a copy of the reference of its own, so QA cannot tell whether it '
    'ran the answer'
)
"""Why a plain answer's run is undecided when the runs of the empty and stub answers ran the
reference's bytes as well."""


def answer_execution_problem(result: RunResult, targets: set[str]) -> str | None:
    """Say what QA is missing to know that the verifier ran the answer behind *result*.

    With no receipt at all, the verifier got nothing back from the answer: it was graded
    unrun. With receipts for other files only, the answer may have run inside one of them,
    which QA cannot tell from code that has nothing to do with it: :data:`UNMATCHED`.
    """
    # ponytail: a script of the verifier's own that imports the answer, or the answer with
    # code added to it, is not matched. Watching the script's imports needs a profile hook
    # in QA runs only, so QA would not grade what an ordinary run grades.
    # ponytail: a call that raises leaves no receipt, so a verifier whose every call of the
    # reference raises fails here. Counting those needs the server to say the call began.
    if ran_target(result, targets):
        return None
    if _receipt_lines(result):
        return UNMATCHED
    return (
        'never ran the reference: no call or read returned through load_solution() or '
        'load_files(), and nothing ran through run_solution()'
    )


def patch_execution_problem(
    result: RunResult, targets: set[str], *, mutant: bool = False
) -> str | None:
    """Check the actual judge run's nonce, executed file identity and grading evidence."""
    called, exits = _receipts(result, targets)
    if not called and not exits:
        return 'did not execute patched code through the judge runtime'
    if result.cases:
        return None
    code = (result.metrics or {}).get('tests_exit_code')
    if type(code) is int and (code > 0 if mutant else code == 0) and str(code) in exits:
        return None
    return 'reported no graded cases or matching observed test exit code'


def reference_execution(
    results: Sequence[RunResult], targets: set[str], expected_runs: int, *, patch: bool = True
) -> QACheck:
    """Require runtime execution and grading evidence on each reference run independently.

    A plain answer (*patch* false) needs the execution alone: its verifier may report a bare
    score. Its check is skipped when the verifier ran only code QA cannot match to it.
    """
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
    problem = patch_execution_problem if patch else answer_execution_problem
    unmatched = False
    for index, result in enumerate(results, 1):
        if not result.has_verdict or result.truncated or result.error_type:
            unjudged.append(str(index))
            continue
        found = problem(result, targets)
        if found == UNMATCHED:
            unmatched = True
        elif found:
            missing.append(f'run {index} {found}')
    if missing:
        return QACheck(name='reference_execution', status='fail', details='; '.join(missing))
    if unjudged:
        return QACheck(
            name='reference_execution',
            status='inconclusive',
            details='Unjudged, errored or truncated reference runs: ' + ', '.join(unjudged),
        )
    if unmatched:
        return QACheck(name='reference_execution', status='skip', details=UNMATCHED)
    ran = 'Patched code executed with grading evidence' if patch else 'The verifier ran the answer'
    return QACheck(
        name='reference_execution',
        status='pass',
        details=f'{ran} on all {len(results)} reference runs',
    )
