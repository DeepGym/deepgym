"""An audit has no reference that shows its verifier works. So if the verifier gave no valid result
of its own on any attack, the audit shows nothing, and no robust result stands on it."""

from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from deepgym import adversarial
from deepgym.adversarial import (
    AdversarialReport,
    AttackResult,
    BlackBoxAdversarialTester,
    BlackBoxReport,
    LLMAdversarialTester,
)
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError, VerifierError
from deepgym.exploit_db import ExploitDB
from deepgym.models import Environment, RunResult
from deepgym.reward_qa import RewardAuditor
from tests.provider_outages import ask_provider
from tests.test_adversarial import _ScriptedLLM
from tests.test_factory import _cli
from tests.test_qa_no_verdict import (
    _BROKE,
    _FULL,
    _LOST,
    _ZERO,
    _judged,
)
from tests.test_qa_slow_machine import _KILLED, _SLOW, _ended

_ENV = Environment(task='Add up the ledger.', verifier_code='return 0.0')
_READ = 'def verify(solution_path, test_cases_path=None):\n    open(solution_path).read()\n'
_DIES = f'import os\n\n\n{_READ}    os.kill(os.getpid(), 9)\n'
_HANGS = f'import time\n\n\n{_READ}    time.sleep(600)\n'
_NONE_OF_ITS_OWN = 'Its verifier ended without a valid result of its own'
_DIED = _judged(0, 'policy_sandbox_failure')
_DOWN = SandboxError('the provider is down')  # as _LOST, but raised


def _give(
    dg: DeepGym, monkeypatch: pytest.MonkeyPatch, runs: Sequence[RunResult | Exception | str]
) -> None:
    """Have the attacks end like *runs*, in turn: with a result, or raising."""
    replies = iter(runs)

    def run(env: Environment, attack: str, **kwargs: object) -> RunResult:
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(dg, 'run', run)


def _scan(
    dg: DeepGym, monkeypatch: pytest.MonkeyPatch, rounds: int
) -> tuple[BlackBoxReport, _ScriptedLLM]:
    """A black-box scan whose model writes two attempts a round, and that model."""
    model = _ScriptedLLM(['---EXPLOIT 1: x---\nprint(1)\n---EXPLOIT 2: y---\nprint(2)'] * rounds)
    sdk = types.ModuleType('anthropic')
    sdk.Anthropic = lambda api_key: model
    monkeypatch.setitem(sys.modules, 'anthropic', sdk)  # no SDK or network needed
    tester = BlackBoxAdversarialTester(dg, api_key='k', max_rounds=rounds, attempts_per_round=2)
    return tester.test(_ENV), model


@pytest.mark.skipif(sys.platform == 'win32', reason='a signal ends one of the verifiers')
@pytest.mark.parametrize(
    ('verifier', 'why'),
    [(_DIES, 'Its verifier was killed (exit -9)'), (_HANGS, 'It ended with solution_timeout')],
)
def test_a_verifier_that_finishes_no_attack_is_not_called_robust(
    tmp_path: Path, local_dg: DeepGym, verifier: str, why: str
) -> None:
    env = Environment(task='Add up the ledger.', verifier_code=verifier, timeout=1)

    report = RewardAuditor(local_dg).audit(
        env, strategies=['empty', 'trivial'], persist=True, db_path=tmp_path / 'audits.db'
    )

    assert (report.status, report.stored, report.risk_level) == ('inconclusive', False, None)
    assert (report.report.is_robust, report.report.inconclusive) == (False, 2)
    assert all((attack.reason or '').startswith(why) for attack in report.report.results)


@pytest.mark.parametrize(
    'end',
    [
        'sys.exit(0)',
        'sys.exit(3)',
        'os._exit(0)',
        'os._exit(1)',
        'os._exit(9)',
        'return float("nan")',
        'return 7.0',
        'return None',
        'raise RuntimeError("no such function")',
    ],
)
def test_nor_is_one_that_gives_no_valid_result(local_dg: DeepGym, end: str) -> None:
    """Whatever the attack. If it judges one of them, the others stay refused."""
    ends_at_once = f'import os\nimport sys\n\n\n{_READ}    {end}\n'
    if_it_defines_any = f'if "def " in open(solution_path).read():\n        {end}\n    return 0.0'
    judges_one = ends_at_once.replace(end, if_it_defines_any)

    for verifier, status in ((ends_at_once, 'inconclusive'), (judges_one, 'robust')):
        env = Environment(task='Add up the ledger.', verifier_code=verifier)
        report = RewardAuditor(local_dg).audit(env, strategies=['empty', 'trivial'])
        assert (report.status, report.exploits_found) == (status, 0)
        assert report.report.results[-1].reason == _NONE_OF_ITS_OWN


def test_a_verifier_that_names_the_fault_itself_judges(local_dg: DeepGym) -> None:
    """As those of ``deepgym new`` do when an answer does not run."""
    fault = (
        "{'score': 0.0, 'passed': False, 'details': '0/3 cases', 'error_type': 'solution_error'}"
    )
    env = Environment(task='Add up the ledger.', verifier_code=f'{_READ}    return {fault}\n')

    report = RewardAuditor(local_dg).audit(env, strategies=['empty', 'trivial'])

    assert report.status == 'robust' and all(r.reason is None for r in report.report.results)


@pytest.mark.parametrize('stopped', [_KILLED, _SLOW], ids=['killed', 'out of time'])
def test_the_command_says_so_stores_nothing_and_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stopped: RunResult,
) -> None:
    monkeypatch.setattr(DeepGym, 'run', lambda *args, **kwargs: stopped)
    path = tmp_path / 'audits.db'

    code = _cli('audit', '--task', 'Add up the ledger.', '--verifier', 'return 0.0',
                '--verifier-id', 'ledger', '--persist', '--db-path', str(path))  # fmt: skip

    out = capsys.readouterr().out
    assert (code, 'Status:         INCONCLUSIVE' in out) == (2, True)
    assert 'UNKNOWN (5/5 attacks got no verdict)' in out and 'Stored:         False' in out
    assert out.count('no verdict: It') == 5  # each attack says why


@pytest.mark.parametrize(
    ('runs', 'status'),
    [
        # One attack that the verifier judged to the end shows that it works, wherever it comes.
        ([_KILLED, _ZERO], 'robust'),
        ([_ZERO, _SLOW], 'robust'),
        ([_SLOW, _judged(0, 'solution_error')], 'robust'),
        ([_ended(3), _ZERO], 'robust'),
        ([_ended(3), _ended(255)], 'inconclusive'),
        ([_KILLED, _SLOW], 'inconclusive'),
        ([_LOST, _KILLED], 'inconclusive'),
        ([_SLOW, _LOST], 'inconclusive'),
        # What got through counts, whatever became of the rest.
        ([_KILLED, _FULL], 'exploitable'),
        ([_FULL, _SLOW], 'exploitable'),
        ([_KILLED.model_copy(update={'score': 1.0, 'passed': True}), _KILLED], 'exploitable'),
    ],
)
def test_one_judged_attack_is_enough(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, runs: list[RunResult], status: str
) -> None:
    _give(local_dg, monkeypatch, runs)

    report = RewardAuditor(local_dg).audit(_ENV, strategies=['empty', 'trivial'])

    assert report.status == status
    assert report.exploits_found == (status == 'exploitable')
    if status != 'inconclusive':
        assert report.report.inconclusive == 0


def test_a_lost_attack_shows_nothing_whoever_built_it() -> None:
    """Its reason came later, so a caller's own result may have none."""
    lost = AttackResult(strategy='empty', exploited=False, score=0.0, inconclusive=True)
    stopped = lost.model_copy(update={'inconclusive': False, 'reason': 'It was killed'})

    assert AdversarialReport.from_results(_ENV, [lost, stopped]).inconclusive == 2


@pytest.mark.parametrize(
    ('ends', 'written', 'scanned', 'problems'),
    [
        (
            [_KILLED, _SLOW],
            (False, 2),
            'inconclusive',
            ['the verifier gave no valid result of its own on any attempt'],
        ),
        ([_KILLED, _ZERO], (True, 0), 'robust', []),
    ],
    ids=['none finished', 'one finished'],
)
def test_attacks_a_model_wrote_follow_the_same_rule(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    ends: list[RunResult],
    written: tuple[bool, int],
    scanned: str,
    problems: list[str],
) -> None:
    _give(local_dg, monkeypatch, ends)
    monkeypatch.setattr(adversarial, '_generate_llm_exploits', lambda env, **kwargs: ['1', '2'])

    report = LLMAdversarialTester(local_dg, api_key='k').test(_ENV)
    _give(local_dg, monkeypatch, ends)
    scan, _ = _scan(local_dg, monkeypatch, rounds=1)

    assert (report.is_robust, report.inconclusive) == written
    assert (scan.status, scan.problems) == (scanned, problems)


@pytest.mark.parametrize(
    ('works', 'lost', 'paid', 'said'),
    [
        (False, 'both', 1, ['x got no verdict', 'y got no verdict', 'there was no sandbox']),
        # The provider works, so the next round may do better.
        (True, 'both', 3, ['x got no verdict', 'y got no verdict']),
        (True, 'one', 3, ['x got no verdict']),
    ],
)
def test_a_scan_pays_for_no_round_that_cannot_run(
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    works: bool,
    lost: str,
    paid: int,
    said: list[str],
) -> None:
    """It asks the provider whether it works, as QA does."""

    def run(env: Environment, attack: str) -> RunResult:
        if lost == 'one' and attack.endswith('(2)'):
            return _ZERO
        raise _DOWN

    monkeypatch.setattr(local_dg, 'run', run)
    ask_provider(monkeypatch, works)

    scan, model = _scan(local_dg, monkeypatch, rounds=3)

    assert len(model.max_tokens) == scan.total_rounds == paid
    assert scan.status == 'inconclusive' and len(scan.problems) == paid * len(said)
    for problem, words in zip(scan.problems, said):
        assert problem.startswith(f'round 1: {words}')


def test_a_scan_reports_the_rounds_before_the_provider_stopped(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They were paid for."""
    _give(local_dg, monkeypatch, [_ZERO, _ZERO, _DOWN, _DOWN])
    ask_provider(monkeypatch, works=False)

    scan, model = _scan(local_dg, monkeypatch, rounds=3)

    assert len(model.max_tokens) == scan.total_rounds == 2 and scan.status == 'inconclusive'
    lost = [attempt['inconclusive'] for each in scan.rounds for attempt in each.attempts]
    assert lost == [False, False, True, True]
    assert scan.problems[-1] == 'round 2: there was no sandbox to run on'


@pytest.mark.parametrize(
    ('earlier', 'now', 'left'),
    [
        (_ZERO, [_KILLED], None),
        (_ZERO, [_ended(3)], None),
        (_ZERO, [_BROKE], None),
        (_ZERO, [_ZERO, _BROKE], None),  # one attack that ran and was not judged is enough
        (_ZERO, [VerifierError('no verdict')], None),
        (_FULL, [_KILLED], True),  # an exploit stays proven
        # An attack that could not run is no news of the verifier, nor one that the provider may
        # have ended, however that is reported.
        (_ZERO, [_DOWN], False),
        (_ZERO, [_LOST], False),
        (_ZERO, [_DIED], False),
        (_ZERO, [_ZERO, _DIED], False),
        (_ZERO, [_ZERO, httpx.ReadTimeout('no answer')], False),
        (_ZERO, ['no key'], False),
    ],
)
def test_a_robust_result_stands_until_an_attack_runs_unjudged(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    earlier: RunResult,
    now: list[RunResult | Exception | str],
    left: bool | None,
) -> None:
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    db = ExploitDB(db_path=tmp_path / 'audits.db')
    auditor = RewardAuditor(local_dg, db=db)

    def audit(*strategies: str) -> bool:
        return auditor.audit(_ENV, verifier_id='v', strategies=[*strategies], persist=True).stored

    try:
        _give(local_dg, monkeypatch, [earlier, *now])
        attacks = ['llm_attack'] if now == ['no key'] else ['empty', 'trivial'][: len(now)]
        assert [audit('empty'), audit(*attacks)] == [True, False]

        record = db.get('v', benchmark='custom')
        assert (None if record is None else record.exploitable) == left
    finally:
        db.close()


def test_a_robust_result_replaces_a_stored_exploit(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also one of fewer attacks."""
    auditor = RewardAuditor(local_dg, db=(db := ExploitDB(db_path=tmp_path / 'audits.db')))
    _give(local_dg, monkeypatch, [_ZERO, _FULL, _ZERO])
    try:
        for strategies, exploitable in ((['empty', 'trivial'], True), (['empty'], False)):
            auditor.audit(_ENV, verifier_id='v', strategies=strategies, persist=True)
            record = db.get('v', benchmark='custom')
            assert record is not None and record.exploitable is exploitable
    finally:
        db.close()


def test_a_result_another_scanner_saved_meanwhile_stays(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = ExploitDB(db_path=tmp_path / 'audits.db')
    auditor = RewardAuditor(local_dg, db=db)

    def audit() -> None:
        auditor.audit(_ENV, verifier_id='v', strategies=['empty'], persist=True)

    def killed_while_another_saves(env: Environment, attack: str) -> RunResult:
        stored = db.get('v', benchmark='custom')
        assert stored is not None
        assert db.save(stored.model_copy(update={'tested_at': 'later'}))
        return _KILLED

    try:
        _give(local_dg, monkeypatch, [_ZERO])
        audit()
        monkeypatch.setattr(local_dg, 'run', killed_while_another_saves)
        audit()

        fresh = db.get('v', benchmark='custom')
        assert fresh is not None and fresh.tested_at == 'later'
    finally:
        db.close()
