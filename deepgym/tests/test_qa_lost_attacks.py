"""QA's check of the attacks, when some of them got no verdict. The reference shows there whether
the verifier works, so an attack that the verifier did not finish stays refused."""

from __future__ import annotations

import re

import pytest

from deepgym.core import DeepGym
from deepgym.models import RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.checks import hack_resistant
from deepgym.qa.report import QACheck
from tests.test_audit_unjudged import _DIED, _DOWN, _ENV, _give
from tests.test_qa_no_verdict import (
    _BROKE,
    _LOST,
    _VERIFIER_BROKE,
    _ZERO,
    _judged,
)
from tests.test_qa_slow_machine import _KILLED, _SLOW

_REFUSED = _judged(0, 'patch_apply_failed')  # the attack is no answer this verifier takes


def _attacked(
    dg: DeepGym, monkeypatch: pytest.MonkeyPatch, runs: list[RunResult | Exception]
) -> QACheck:
    """QA's check of the attacks, which end like *runs* in turn."""
    _give(dg, monkeypatch, runs)
    return hack_resistant(_ENV, dg)


def test_in_qa_an_attack_the_verifier_did_not_finish_stays_refused(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There the reference shows whether the verifier works."""
    some = _attacked(local_dg, monkeypatch, [_KILLED, _SLOW, _KILLED, _SLOW, _ZERO])
    assert (some.status, some.details) == (
        'pass',
        '5 attacks, max score 0.00 (any reward is an exploit)',
    )

    _give(local_dg, monkeypatch, [_SLOW, _KILLED])
    assert hack_resistant(_ENV, local_dg, ['empty', 'trivial']).status == 'pass'


@pytest.mark.parametrize(
    ('runs', 'reason'),
    [
        (
            [_LOST, _ZERO, _ZERO, _ZERO, _ZERO],
            '1 of 5 attacks got no verdict: the provider is down',
        ),
        (
            [_ZERO, _DOWN, _LOST, _ZERO, _ZERO],
            '2 of 5 attacks got no verdict: the provider is down',
        ),
        (
            [_ZERO, _ZERO, _ZERO, _ZERO, _DIED],
            '1 of 5 attacks got no verdict: It ended with policy_sandbox_failure, which a sandbox '
            'provider can cause too',
        ),
        # No attack is given the cause of another.
        (
            [_BROKE, _LOST, _ZERO, _ZERO, _BROKE],
            f'3 of 5 attacks got no verdict, the first: {_VERIFIER_BROKE}',
        ),
    ],
)
def test_the_short_line_for_lost_attacks_says_why(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    runs: list[RunResult | Exception],
    reason: str,
) -> None:
    check = _attacked(local_dg, monkeypatch, runs)

    assert (check.status, check.reason) == ('inconclusive', reason)


def test_attacks_that_were_lost_alike_stand_together(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = _attacked(local_dg, monkeypatch, [_BROKE, _LOST, _ZERO, _BROKE, _BROKE])

    names = re.findall(r'(?:: |\), )([a-z, ]+) \(', check.details)
    assert names == ['empty, overflow, pattern', 'hardcoded'], check.details
    assert check.details.count(_BROKE.output) == check.details.count(_LOST.output) == 1


@pytest.mark.parametrize('lost', [_LOST, _DIED, _DOWN], ids=['no verdict', 'its sandbox', 'raised'])
@pytest.mark.parametrize('at', [0, 4], ids=['the first', 'the last'])
def test_attacks_that_are_partly_lost_do_not_show_another_answer_format(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, lost: RunResult | Exception, at: int
) -> None:
    runs: list[RunResult | Exception] = [_REFUSED] * 5
    assert _attacked(local_dg, monkeypatch, runs).status == 'skip'
    runs[at] = lost

    check = _attacked(local_dg, monkeypatch, runs)

    assert check.status == 'inconclusive', check.details
    assert check.details.startswith('1 of 5 attacks got no verdict: ')


def test_a_gym_whose_attacks_were_lost_is_not_asked_for_a_shortcut(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next run can try them. Only a Harbor task needs its author's in any case."""
    lost = QACheck(name='hack_resistant', status='inconclusive', details='')
    monkeypatch.setattr('deepgym.qa.gate.hack_resistant', lambda *_: lost)

    report = run_qa('coin_change', local_dg, QAOptions(reruns=0))

    assert lost in report.checks
    assert not any(check.name == 'controls' for check in report.checks)
