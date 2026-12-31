"""What a verifier prints: valid protocol, its cases, and a reason for each failed one."""

from __future__ import annotations

import re
from collections.abc import Sequence

from deepgym.models import Environment, RunResult
from deepgym.qa.checks import solved
from deepgym.qa.evidence import as_evidence, error_names, killed, verifier_broke, why_unproven
from deepgym.qa.report import QACheck
from deepgym.sandbox import FAILED_AFTER_READING, NO_VALID_VERDICT

_PROTOCOL_ERRORS = frozenset({'verifier_error', 'invalid_score'})
"""error_type values meaning the verifier's output broke the protocol."""
_PRINTED = r"""(?:'[^'\\]*(?:\\.[^'\\]*)*'|"[^"\\]*(?:\\.[^"\\]*)*")"""
_EXIT = re.compile(rf'\bstdout: {_PRINTED} exit_code=(-?\d+) stderr: ')
"""How the error of a verifier that printed no result says what it ended with. What it did print
stands before that as Python writes a string, so its own text is never taken for the code."""
_NOT_READ = re.compile(f'(?:{NO_VALID_VERDICT}|{FAILED_AFTER_READING}): ')
"""And how a judged 0 says it."""


def answer_protocol_check(
    env: Environment, checks: Sequence[QACheck], results: Sequence[RunResult]
) -> QACheck:
    """:func:`protocol_check` of a single-turn *env*'s *results*, which *checks* judged."""
    # Only a patch's execution check asks for grading evidence, so only it stands in for cases.
    path = env.reference_solution_path
    patch = path is not None and path.suffix == '.diff'
    witnessed = patch and any(c.name == 'reference_execution' and c.passed for c in checks)
    return protocol_check(results, witnessed_reference=witnessed)


def protocol_check(results: Sequence[RunResult], *, witnessed_reference: bool = False) -> QACheck:
    """Check the verifier's output: valid protocol, per-case results, reasons on failures.

    *results* starts with a reference run. Every run must parse as protocol JSON
    with a matching exit code, unless the verifier was killed before it could, as a machine short
    of memory does it. The reference run must report its cases, a verifier that returns a dict
    must say in it whether the answer passed, and that a reference with full marks did, and every
    failed case must say why (``error`` or ``actual_summary``). A verifier that breaks by itself on
    every run fails. Any other run without a verdict shows nothing of this, so unless another run
    breaks a rule the check is inconclusive. A pass names a printed ``passed`` that only counts as
    true or false, such as 1.
    """
    reference, *others = results
    results = [as_evidence(reference, must_pass=True), *map(as_evidence, others)]
    broken = [result.output for result in results if _breaks_it(result)]
    if said := _NOT_READ.match(results[0].output):  # and the reference is no reason for it
        broken.insert(0, results[0].output[said.end() :])
    if broken:
        details = f'verifier output breaks the protocol: {broken[0].strip()}'
        return QACheck(name='protocol', status='fail', details=details)
    if all(map(verifier_broke, results)):
        first = results[0]
        details = f'the verifier broke on every run: {why_unproven(first)}: {first.output.strip()}'
        return QACheck(name='protocol', status='fail', details=details)
    missing = []
    if results[0].has_verdict and not results[0].cases and not witnessed_reference:
        missing.append(
            "the reference run reports no per-case results; return a 'cases' list "
            '(id, passed, error) so every failure says why'
        )
    if results[0].passed_from_score:
        missing.append(
            "the verifier returns no 'passed', so only an answer with full marks counts as solved; "
            "say it in the dict, as in {'score': score, 'passed': score > 0.999999}"
        )
    if missing:
        return QACheck(name='protocol', status='fail', details='. Also, '.join(missing))
    if solved(results[0]) and not results[0].passed:
        details = (
            f'the reference scores {results[0].score}, but the verifier does not say that it '
            'passed; full marks are a score > 0.999999'
        )
        return QACheck(name='protocol', status='fail', details=details)
    # Keyed by id, so a case that several runs failed without a reason is named once.
    silent = dict.fromkeys(
        case.id or '?'
        for result in results
        for case in result.cases or []
        if not case.passed and not (case.error or case.actual_summary)
    )
    if silent:
        details = (
            f'failed cases without a reason: {", ".join(silent)}; '
            "set 'error' (or 'actual_summary') on every failed case"
        )
        return QACheck(name='protocol', status='fail', details=details)
    if lost := sum(not result.has_verdict for result in results):
        details = (
            f'{lost} of {len(results)} runs got no verdict ({error_names(results)}), '
            'so what they report is unknown'
        )
        return QACheck(name='protocol', status='inconclusive', details=details)
    details = (
        f'{len(results[0].cases)} cases per run; every failed case says why'
        if results[0].cases
        else 'the reference test driver executed patched code and exited successfully'
    )
    if odd := [result for result in results if result._passed_as is not None]:
        details += (
            f". But the verifier prints {odd[0]._passed_as!r} for 'passed', which counts as "
            f'{str(odd[0].passed).lower()}: print true or false itself, as in '
            "{'score': score, 'passed': score > 0.999999}"
        )
    return QACheck(name='protocol', status='pass', details=details, noted=bool(odd))


def _breaks_it(result: RunResult) -> bool:
    """Whether what the verifier printed is no protocol, and not only lost."""
    ended = _EXIT.search(result.output)
    return result.error_type in _PROTOCOL_ERRORS and not (ended and killed(int(ended[1])))
