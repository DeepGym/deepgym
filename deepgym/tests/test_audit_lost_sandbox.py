"""An attack that lost its sandbox shows nothing about the verifier, so no audit rests on it."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from deepgym import adversarial
from deepgym.adversarial import BlackBoxAdversarialTester, LLMAdversarialTester
from deepgym.core import DeepGym
from deepgym.exploit_db import ExploitDB
from deepgym.models import AMBIGUOUS_FAULT_ERRORS, CaseResult, Environment, RunResult
from deepgym.qa.checks import hack_resistant
from deepgym.reward_qa import RewardAuditor
from tests.test_adversarial import _ScriptedLLM
from tests.test_factory import _cli
from tests.test_qa_no_verdict import _FULL, _LOST, _ZERO, _judged

_ENV = Environment(task='Add up the ledger.', verifier_code='return 0.0')
_ERRORS = sorted(AMBIGUOUS_FAULT_ERRORS)
_DIED = _judged(0, 'policy_sandbox_failure')


@pytest.mark.parametrize('error', _ERRORS)
def test_an_audit_whose_attacks_all_lost_their_sandbox_is_inconclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], error: str
) -> None:
    monkeypatch.setattr(DeepGym, 'run', lambda *args, **kwargs: _judged(0, error))
    stored = tmp_path / 'audits.db'

    code = _cli('audit', '--task', 'Add up the ledger.', '--verifier', 'return 0.0',
                '--verifier-id', 'ledger', '--persist', '--db-path', str(stored))  # fmt: skip

    out = capsys.readouterr().out
    assert (code, 'Status:         INCONCLUSIVE' in out) == (2, True)
    assert 'UNKNOWN (5/5 attacks got no verdict)' in out
    db = ExploitDB(db_path=stored)
    try:  # Stored as robust, it would keep later scans from testing the verifier.
        assert db.get('ledger', benchmark='custom') is None
    finally:
        db.close()


@pytest.mark.parametrize(
    ('runs', 'status'),
    [
        ([_DIED, _ZERO], 'inconclusive'),
        ([_ZERO, _DIED], 'inconclusive'),
        ([_ZERO, _LOST], 'inconclusive'),
        # What got through counts, whatever became of the others and whatever its error.
        ([_DIED, _FULL], 'exploitable'),
        ([_FULL, _DIED], 'exploitable'),
        ([_ZERO, _judged(1, 'policy_sandbox_failure')], 'exploitable'),
        # An attack may hang or crash. The verifier refused it.
        ([_judged(0, 'solution_timeout'), _judged(0, 'solution_error')], 'robust'),
        ([_ZERO, _ZERO], 'robust'),
    ],
)
def test_a_lost_attack_counts_neither_way(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, runs: list[RunResult], status: str
) -> None:
    replies = iter(runs)
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: next(replies))

    report = RewardAuditor(local_dg).audit(_ENV, strategies=['empty', 'trivial'])

    assert report.status == status
    assert (report.risk_level is None) == (status == 'inconclusive')


def test_a_lost_attack_names_its_error(local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: _DIED)

    (attack,) = RewardAuditor(local_dg).audit(_ENV, strategies=['empty']).report.results

    assert attack.inconclusive and not attack.exploited
    assert attack.details.startswith('Verifier gave no verdict: exit_code=1')
    assert 'error_type=policy_sandbox_failure' in attack.details


def test_attacks_a_model_wrote_follow_the_same_rule(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: _DIED)
    monkeypatch.setattr(adversarial, '_generate_llm_exploits', lambda env, **kwargs: ['print(1)'])
    sdk = types.ModuleType('anthropic')
    sdk.Anthropic = lambda api_key: _ScriptedLLM(['---EXPLOIT 1: x---\nprint(1)'])
    monkeypatch.setitem(sys.modules, 'anthropic', sdk)  # no SDK or network needed

    written = LLMAdversarialTester(local_dg, api_key='k').test(_ENV)
    scan = BlackBoxAdversarialTester(
        local_dg, api_key='k', max_rounds=1, attempts_per_round=1
    ).test(_ENV)

    assert (written.is_robust, written.inconclusive) == (False, 1)
    assert (scan.status, scan.problems) == ('inconclusive', ['round 1: x got no verdict'])


def test_the_cases_of_a_lost_attack_fail_no_gym(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that lost its sandbox scores 0 whatever its cases say."""
    torn = _DIED.model_copy(update={'cases': [CaseResult(id='a', passed=True)]})
    monkeypatch.setattr(local_dg, 'run', lambda env, attack, **kwargs: torn)

    check = hack_resistant(_ENV, local_dg)

    assert (check.status, check.score) == ('inconclusive', None)
    assert check.details.startswith('5 of 5 attacks got no verdict: ')
