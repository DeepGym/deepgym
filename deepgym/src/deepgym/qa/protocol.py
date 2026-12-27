"""What a verifier prints: valid protocol, its cases, and a reason for each failed one."""

from __future__ import annotations

import re
from collections.abc import Sequence

from deepgym.models import Environment, RunResult
from deepgym.qa.checks import solved
from deepgym.qa.evidence import as_evidence, error_names, verifier_broke, why_unproven
from deepgym.qa.report import QACheck
from deepgym.sandbox import FAILED_AFTER_READING, NO_VALID_VERDICT

_PROTOCOL_ERRORS = frozenset({'verifier_error', 'invalid_score'})
"""error_type values meaning the verifier's output broke the protocol."""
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
    with a matching exit code, the reference run must report its cases, a verifier that
    returns a dict must say in it whether the answer passed, and that a reference with full
    marks did, and every failed case must say why (``error`` or ``actual_summary``). A
    verifier that breaks by itself on every run fails. Any other run without a verdict shows
    nothing of this, so unless another run breaks a rule the check is inconclusive.
    """
    reference, *others = results
    results = [as_evidence(reference, must_pass=True), *map(as_evidence, others)]
    broken = [result.output for result in results if result.error_type in _PROTOCOL_ERRORS]
    if said := _NOT_READ.match(results[0].output):  # and the reference is no reason for it
        broken.insert(0, results[0].output[said.end() :])
    if broken:
        details = f'verifier output breaks the protocol: {broken[0].strip()}'
        return QACheck(name='protocol', status='fail', details=details)
    if all(map(verifier_broke, results)):
        first = results[0]
        details = f'the verifier broke on every run: {why_unproven(first)}: {first.output.strip()}'
        return QACheck(name='protocol', status='fail', details=details)
    if results[0].has_verdict and not results[0].cases and not witnessed_reference:
        details = (
            "the reference run reports no per-case results; return a 'cases' list "
            '(id, passed, error) so every failure says why'
        )
        return QACheck(name='protocol', status='fail', details=details)
    if results[0].passed_from_score:
        details = (
            "the verifier returns no 'passed', so only an answer with full marks counts as solved; "
            "say it in the dict, as in {'score': score, 'passed': score > 0.999999}"
        )
        return QACheck(name='protocol', status='fail', details=details)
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
    return QACheck(name='protocol', status='pass', details=details)
