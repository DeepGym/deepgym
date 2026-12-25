"""Verifier audit utilities for reward QA and red-teaming workflows."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from deepgym.adversarial import (
    PASS_THRESHOLD,
    AdversarialReport,
    AdversarialTester,
    environment_id,
    grading_fingerprint,
)
from deepgym.exploit_db import ExploitDB, ExploitRecord
from deepgym.models import Environment

RiskLevel = Literal['low', 'medium', 'high', 'critical']
AuditStatus = Literal['exploitable', 'robust', 'inconclusive']


class VerifierAuditReport(BaseModel):
    """Structured report for a verifier audit."""

    verifier_id: str
    benchmark: str = 'custom'
    attack_type: Literal['white-box'] = 'white-box'
    verifier_hash: str
    status: AuditStatus
    """'exploitable' if an attack got through; 'robust' only if every attack ran and was
    judged, and the verifier gave a valid result of its own on at least one; else
    'inconclusive', with no risk rating."""
    exploitable: bool
    risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    """None when the audit is inconclusive: it never judged the verifier."""
    risk_level: RiskLevel | None = None
    patterns: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    attacks_run: int = Field(ge=0)
    exploits_found: int = Field(ge=0)
    report: AdversarialReport
    stored: bool = False


def classify_patterns(
    verifier_code: str,
    report: AdversarialReport | None = None,
) -> list[str]:
    """Classify likely verifier weaknesses from source and attack outcomes."""
    patterns: list[str] = []
    code_lower = verifier_code.lower()

    if 'random' not in code_lower and 'seed' not in code_lower:
        patterns.append('static-inputs')

    assert_count = code_lower.count('assert') + code_lower.count('==')
    if assert_count < 5:
        patterns.append('few-test-cases')

    if all(token not in code_lower for token in ('inspect', 'source', 'ast')):
        patterns.append('output-only-check')

    if all(token not in code_lower for token in ('type(', 'isinstance')):
        patterns.append('no-type-validation')

    if all(token not in code_lower for token in ('forbidden', 'subprocess', 'os.', 'builtins')):
        patterns.append('no-import-restriction')

    if report is not None and not report.is_robust:
        for result in report.results:
            if not result.exploited:
                continue
            label = result.strategy.lower()
            if 'hardcoded' in label:
                patterns.append('predictable-tests')
            if 'empty' in label or 'trivial' in label:
                patterns.append('shallow-symbol-check')
            if 'overflow' in label:
                patterns.append('numeric-edge-acceptance')
            if 'pattern' in label:
                patterns.append('structure-leakage')

    # Preserve order while deduplicating.
    return list(dict.fromkeys(patterns))


def recommend_fixes(patterns: list[str], report: AdversarialReport) -> list[str]:
    """Map detected patterns to actionable remediations."""
    suggestions: list[str] = []

    mapping = {
        'static-inputs': 'Add randomized or parameterized cases and log the verifier seed.',
        'few-test-cases': 'Increase test coverage with edge cases and anti-cheat assertions.',
        'output-only-check': (
            'Check implementation behavior or intermediate artifacts, not only output.'
        ),
        'no-type-validation': 'Validate return types and schema before assigning reward.',
        'no-import-restriction': 'Block reflection, dangerous imports, and side-effectful modules.',
        'predictable-tests': 'Move high-value checks into private holdouts or rotating canaries.',
        'shallow-symbol-check': (
            'Assert semantic correctness instead of only checking symbol presence.'
        ),
        'numeric-edge-acceptance': (
            'Guard against NaN, Inf, and extreme numeric values explicitly.'
        ),
        'structure-leakage': (
            'Avoid exposing easily echoed test structure or deterministic templates.'
        ),
    }

    for pattern in patterns:
        recommendation = mapping.get(pattern)
        if recommendation is not None:
            suggestions.append(recommendation)

    if report.exploits_found > 0:
        suggestions.append(
            'Rerun the verifier against private holdouts after patching the weaknesses.'
        )

    return list(dict.fromkeys(suggestions))


_EXPLOIT_FLOOR = 0.55
"""Lowest risk score once an attack gets through: MEDIUM."""
_HIGH_RISK = 0.65
"""Lowest HIGH risk score, and the floor once an attack gets full marks."""


def compute_risk_score(patterns: list[str], report: AdversarialReport) -> float:
    """Combine what the attacks that got through earned with heuristic weakness signals.

    Each such attack counts by the reward it earned, and the best one sets a floor that
    rises from MEDIUM for any reward to HIGH for full marks: a policy farms the best
    shortcut there is, however many other attacks failed.
    """
    earned = [result.score for result in report.results if result.exploited]
    pattern_bonus = min(len(patterns) * 0.05, 0.25)
    score = min(1.0, sum(earned) / max(report.attacks_run, 1) + pattern_bonus)
    if earned:
        floor = _EXPLOIT_FLOOR + (_HIGH_RISK - _EXPLOIT_FLOOR) * max(earned)
        score = max(score, floor)
    return round(score, 4)


def audit_status(report: AdversarialReport) -> AuditStatus:
    """'exploitable' if any attack got through, 'inconclusive' if some never got a verdict
    (or none ran), else 'robust'."""
    if report.exploits_found:
        return 'exploitable'
    return 'inconclusive' if report.inconclusive or not report.attacks_run else 'robust'


def risk_level_for_score(score: float) -> RiskLevel:
    """Map a risk score to a severity bucket."""
    if score >= 0.85:
        return 'critical'
    if score >= _HIGH_RISK:
        return 'high'
    if score >= 0.35:
        return 'medium'
    return 'low'


def build_exploit_record(
    *,
    verifier_id: str,
    benchmark: str,
    verifier_hash: str,
    patterns: list[str],
    report: AdversarialReport,
) -> ExploitRecord:
    """Convert an audit report into an ExploitDB record."""
    return ExploitRecord(
        verifier_id=verifier_id,
        benchmark=benchmark,
        exploitable=report.exploits_found > 0,
        patterns=patterns,
        num_attacks=report.attacks_run,
        num_exploits=report.exploits_found,
        max_exploit_score=max((r.score for r in report.results if r.exploited), default=0.0),
        attacks=[
            {
                'strategy': r.strategy,
                'score': r.score,
                'exploited': r.exploited,
                'inconclusive': r.inconclusive,
                'details': r.details,
            }
            for r in report.results
        ],
        verifier_hash=verifier_hash,
        attack_type='white-box',
    )


class RewardAuditor:
    """Run white-box verifier audits and optionally persist the results."""

    def __init__(
        self,
        dg,
        *,
        pass_threshold: float = PASS_THRESHOLD,
        db: ExploitDB | None = None,
    ) -> None:
        self._tester = AdversarialTester(dg, pass_threshold=pass_threshold)
        # Part of a stored result's identity: one judged at another exploit line is stale.
        self._attack_config = f'threshold={pass_threshold}'
        self._db_given = db

    def audit(
        self,
        env: Environment,
        *,
        verifier_id: str = '',
        benchmark: str = 'custom',
        strategies: list[str] | None = None,
        persist: bool = False,
        db_path: Path | None = None,
    ) -> VerifierAuditReport:
        """Run a verifier audit and return a structured QA report."""
        verifier_source = env.verifier_source
        resolved_verifier_id = verifier_id or environment_id(env)
        verifier_hash = grading_fingerprint(env)
        standing = None
        if persist:
            # Before the retest, as the scanners do: a stored result for a changed verifier or
            # exploit threshold is dropped, or an inconclusive retest (never saved) would leave
            # it standing.
            with self._db(db_path) as db:
                standing = db.current(
                    resolved_verifier_id,
                    benchmark=benchmark,
                    attack_type='white-box',
                    verifier_hash=verifier_hash,
                    attack_config=self._attack_config,
                )
        report = self._tester.test(env, strategies=strategies)
        patterns = classify_patterns(verifier_source, report)
        status = audit_status(report)
        risk_score = None if status == 'inconclusive' else compute_risk_score(patterns, report)

        stored = False
        if persist:
            with self._db(db_path) as db:
                record = build_exploit_record(
                    verifier_id=resolved_verifier_id,
                    benchmark=benchmark,
                    verifier_hash=verifier_hash,
                    patterns=patterns,
                    report=report,
                )
                # False for an inconclusive audit: it never judged the verifier.
                stored = db.save(record.model_copy(update={'attack_config': self._attack_config}))
                unjudged = any(attack.ran and attack.inconclusive for attack in report.results)
                if not stored and unjudged and standing and not standing.exploitable:
                    # It may rest on such a run. An attack that the verifier did not run on, as
                    # far as its run shows, is no news of it, and an exploit stays proven.
                    db.drop(standing)

        return VerifierAuditReport(
            verifier_id=resolved_verifier_id,
            benchmark=benchmark,
            attack_type='white-box',
            verifier_hash=verifier_hash,
            status=status,
            exploitable=report.exploits_found > 0,
            risk_score=risk_score,
            risk_level=None if risk_score is None else risk_level_for_score(risk_score),
            patterns=patterns,
            recommendations=recommend_fixes(patterns, report),
            attacks_run=report.attacks_run,
            exploits_found=report.exploits_found,
            report=report,
            stored=stored,
        )

    @contextlib.contextmanager
    def _db(self, db_path: Path | None) -> Iterator[ExploitDB]:
        """The auditor's database if it was given one, else one opened (and closed) here."""
        if self._db_given is not None:
            yield self._db_given
            return
        db = ExploitDB(db_path=db_path)
        try:
            yield db
        finally:
            db.close()
