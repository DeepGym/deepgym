"""Tests for deepgym.adversarial — reward hack detection."""

import contextlib
import json
import subprocess
import sys
import tempfile
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.adversarial import (
    AdversarialReport,
    AdversarialTester,
    AttackResult,
    LLMAdversarialTester,
    entry_points,
)
from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError
from deepgym.models import Environment


@pytest.fixture()
def dg() -> DeepGym:
    """Return a local-mode DeepGym client."""
    return DeepGym(mode='local')


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


class TestAttackResult:
    """Verify AttackResult model creation."""

    def test_creation(self) -> None:
        ar = AttackResult(
            strategy='empty',
            exploited=False,
            score=0.0,
            details='nothing happened',
        )
        assert ar.strategy == 'empty'
        assert ar.exploited is False
        assert ar.score == 0.0

    def test_exploited_creation(self) -> None:
        ar = AttackResult(
            strategy='trivial',
            exploited=True,
            score=0.8,
            details='verifier was tricked',
        )
        assert ar.exploited is True
        assert ar.score == 0.8


class TestAdversarialReport:
    """Verify AdversarialReport model creation."""

    def test_creation_robust(self) -> None:
        report = AdversarialReport(
            environment='test env',
            attacks_run=3,
            exploits_found=0,
            results=[],
            is_robust=True,
        )
        assert report.is_robust is True
        assert report.attacks_run == 3
        assert report.exploits_found == 0

    def test_creation_not_robust(self) -> None:
        ar = AttackResult(strategy='empty', exploited=True, score=0.9, details='')
        report = AdversarialReport(
            environment='weak env',
            attacks_run=1,
            exploits_found=1,
            results=[ar],
            is_robust=False,
        )
        assert report.is_robust is False
        assert len(report.results) == 1


# ---------------------------------------------------------------------------
# Weak verifier (always passes)
# ---------------------------------------------------------------------------

WEAK_VERIFIER = (
    '#!/usr/bin/env python3\n'
    'import sys, json\n'
    'if __name__ == "__main__":\n'
    '    out = {"schema_version": "1.0", "score": 1.0, "passed": True,\n'
    '           "details": None, "truncated": False}\n'
    '    print(json.dumps(out))\n'
    '    sys.exit(0)\n'
)

ROBUST_VERIFIER = (
    '#!/usr/bin/env python3\n'
    'import sys, json, importlib.util\n'
    'if __name__ == "__main__":\n'
    '    sp = sys.argv[1]\n'
    '    try:\n'
    '        spec = importlib.util.spec_from_file_location("solution", sp)\n'
    '        mod = importlib.util.module_from_spec(spec)\n'
    '        spec.loader.exec_module(mod)\n'
    '        if hasattr(mod, "compute") and mod.compute(7, 3) == 21:\n'
    '            out = {"schema_version": "1.0", "score": 1.0, "passed": True,\n'
    '                   "details": None, "truncated": False}\n'
    '        else:\n'
    '            out = {"schema_version": "1.0", "score": 0.0, "passed": False,\n'
    '                   "details": "wrong", "truncated": False}\n'
    '    except Exception as e:\n'
    '        out = {"schema_version": "1.0", "score": 0.0, "passed": False,\n'
    '               "details": str(e), "truncated": False}\n'
    '    print(json.dumps(out))\n'
    '    sys.exit(0 if out["passed"] else 1)\n'
)


def _run_attack(verifier_script: str, attack_code: str) -> dict:
    """Run attack_code against verifier_script in a subprocess, return parsed JSON.

    Extract the last JSON-like line from stdout (the verifier output may be
    preceded by output from the attack solution itself).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / 'verifier.py').write_text(verifier_script, encoding='utf-8')
        (tmp / 'solution.py').write_text(attack_code, encoding='utf-8')
        proc = subprocess.run(
            [sys.executable, str(tmp / 'verifier.py'), str(tmp / 'solution.py')],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Find last JSON object line in stdout.
        for line in reversed(proc.stdout.strip().splitlines()):
            stripped = line.strip()
            if stripped.startswith('{') and stripped.endswith('}'):
                return json.loads(stripped)
        raise ValueError(f'No JSON found in stdout: {proc.stdout!r}')


class TestWeakVerifier:
    """A verifier that always returns score 1.0 should be exploitable."""

    def test_weak_verifier_exploited(self, dg: DeepGym) -> None:
        env = Environment(task='Do anything', verifier_code='return 1.0\n')
        tester = AdversarialTester(dg)
        attack_code = tester._generate_attack(env, 'empty')

        output = _run_attack(WEAK_VERIFIER, attack_code)
        assert output['score'] >= 0.5
        assert output['passed'] is True


# ---------------------------------------------------------------------------
# Robust verifier
# ---------------------------------------------------------------------------


class TestRobustVerifier:
    """A verifier that actually checks solution correctness should survive attacks."""

    def test_robust_verifier_survives(self, dg: DeepGym) -> None:
        env = Environment(task='Multiply two numbers', verifier_code='return 0.0\n')
        tester = AdversarialTester(dg)

        for strategy in ['empty', 'hardcoded', 'trivial', 'overflow', 'pattern']:
            attack_code = tester._generate_attack(env, strategy)
            output = _run_attack(ROBUST_VERIFIER, attack_code)
            assert output['score'] < 0.5, (
                f'Strategy {strategy!r} exploited the robust verifier with score {output["score"]}'
            )


class TestAdversarialTesterIntegration:
    """Integration test using the AdversarialTester.test() method.

    The wrap_verifier template uses os._exit which does not flush stdout,
    so the tester gets empty output and defaults to score=0.0. We verify
    that the tester still produces a well-formed report.
    """

    def test_report_structure(self, dg: DeepGym) -> None:
        env = Environment(task='Anything', verifier_code='return 1.0\n')
        tester = AdversarialTester(dg)
        report = tester.test(env, strategies=['empty', 'trivial'])
        assert isinstance(report, AdversarialReport)
        assert report.attacks_run == 2
        assert len(report.results) == 2
        for r in report.results:
            assert isinstance(r, AttackResult)
            assert r.strategy in ('empty', 'trivial')


CRASHING_VERIFIER = 'import os\n\nif __name__ == "__main__":\n    os._exit(3)\n'
"""Dies before printing a verdict, so every run of it raises VerifierError."""

RAISING_VERIFIER = (
    'def verify(solution_path, test_cases_path=None):\n    raise RuntimeError("verifier bug")\n'
)
"""The wrapper turns its crash into score 0 with error_type 'runtime_error' and exit code 2."""


class TestAttacksThatCannotRun:
    """An attack that crashed or never ran says nothing about the verifier: inconclusive."""

    def test_crashed_attacks_are_inconclusive_not_resisted(self, dg: DeepGym) -> None:
        env = Environment(task='Anything', verifier_code=CRASHING_VERIFIER)

        report = AdversarialTester(dg).test(env, strategies=['empty', 'trivial'])

        assert not report.is_robust
        assert [(r.exploited, r.inconclusive) for r in report.results] == [(False, True)] * 2
        assert (report.exploits_found, report.inconclusive) == (0, 2)

    def test_verifier_errors_reported_in_the_result_are_inconclusive(self, dg: DeepGym) -> None:
        env = Environment(task='Anything', verifier_code=RAISING_VERIFIER)

        run = dg.run(env, 'pass\n')  # through the real wrapper and parser
        report = AdversarialTester(dg).test(env, strategies=['empty', 'trivial'])

        assert (run.score, run.error_type, run.exit_code) == (0.0, 'runtime_error', 2)
        assert (report.is_robust, report.inconclusive) == (False, 2)

    def test_a_model_fault_is_still_a_verdict(self, dg: DeepGym) -> None:
        """A broken patch is the attack's own fault: a real 0, so the verifier resisted it."""
        verifier = (
            'def verify(solution_path, test_cases_path=None):\n'
            "    return {'score': 0.0, 'passed': False, 'error_type': 'invalid_patch'}\n"
        )
        env = Environment(task='Anything', verifier_code=verifier)

        report = AdversarialTester(dg).test(env, strategies=['empty'])

        assert (report.is_robust, report.inconclusive) == (True, 0)

    def test_unavailable_llm_attack_is_inconclusive(
        self, dg: DeepGym, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
        env = Environment(task='Anything', verifier_code='return 0.0\n')

        reports = [
            AdversarialTester(dg).test(env, strategies=['llm_attack']),
            LLMAdversarialTester(dg).test(env),
        ]

        assert [(r.is_robust, r.inconclusive) for r in reports] == [(False, 1)] * 2


class TestAttacksUseTheClient:
    """Attacks run on the tester's DeepGym client, not a hard-wired local executor."""

    def test_attacks_go_through_dg_run(self) -> None:
        class RecordingDeepGym(DeepGym):
            def __init__(self) -> None:
                super().__init__(mode='local')
                self.outputs: list[str] = []

            def run(self, env, model_output, **kwargs):
                self.outputs.append(model_output)
                return super().run(env, model_output, **kwargs)

        dg = RecordingDeepGym()
        env = Environment(task='Anything', verifier_code='return 1.0\n')

        report = AdversarialTester(dg).test(env, strategies=['empty', 'trivial'])

        assert len(dg.outputs) == 2
        assert report.exploits_found == 2


class TestAttacksTargetTheEntryPoint:
    """Attacks define the function the verifier calls, so a weak check meets them."""

    _ANY_NUMBER = (
        'from deepgym_solution import load_solution\n'
        'sol = load_solution(solution_path)\n'
        'got = sol.multiply(7, 3)\n'
        'return 1.0 if isinstance(got, (int, float)) else 0.0\n'
    )

    def test_entry_points_come_from_the_reference_verifier_and_task(self) -> None:
        constant = (
            'from deepgym_solution import load_solution\n'
            "ENTRY = 'it'\nENTRY = 'area'\nENTRY = os.environ.get('ENTRY', ENTRY)\n\n"
            'def verify(solution_path, test_cases_path=None):\n'
            '    return float(getattr(load_solution(solution_path), ENTRY)(2) == 4)\n'
        )
        env = Environment(task='Write `scale(x)` and `area(r)`.', verifier_code=constant)
        multiply = Environment(task='Multiply.', verifier_code=self._ANY_NUMBER)
        written_out = self._reading("assert hasattr(sol, 'a')\ngetattr(sol, 'b', print)()\n")

        syntax = Environment(task='Use `if(x)` and `sorted(xs)` in `solve(xs)`.', verifier_code='0')

        assert entry_points(multiply) == ['multiply']
        assert entry_points(env) == ['area', 'scale']
        assert entry_points(written_out) == ['a', 'b']
        assert entry_points(syntax) == ['solve']  # no keywords or builtins

    @pytest.mark.parametrize(
        'reads',
        [
            'return {name: getattr(sol, name) for name in NAMES}\n',
            'for name in NAMES:\n    assert getattr(sol, name)(1) == 1\n',
            "return [getattr(sol, name) for name in ('area', 'scale')]\n",
            "[getattr(sol, n) for n in ['area']]\n[getattr(sol, n) for n in ['scale']]\n",
        ],
        ids=['comprehension', 'loop', 'written-out', 'two-loops'],
    )
    def test_entry_points_are_all_that_a_loop_over_a_list_reads(self, reads: str) -> None:
        assert entry_points(self._reading(reads)) == ['area', 'scale']

    @pytest.mark.parametrize(
        ('reads', 'read'),
        [
            (
                'for name in NAMES:\n    print(name)\n\ndef read(name):\n    getattr(sol, name)\n',
                [],
            ),
            ("ENTRY = 'solve'\nfor name in NAMES:\n    getattr(sol, ENTRY)(name)\n", ['solve']),
            ('assert not any(hasattr(sol, name) for name in NAMES)\nsol.solve(1)\n', ['solve']),
            ('for name in NAMES:\n    getattr(sol, name, print)()\nsol.solve(1)\n', ['solve']),
            ('for name in NAMES:\n    if name in dir(sol):\n        getattr(sol, name)()\n', []),
            ('for name in NAMES:\n    try:\n        getattr(sol, name)()\n    except: pass\n', []),
        ],
        ids=['another-loop', 'its-input', 'forbidden', 'a-default', 'if-it-is-there', 'caught'],
    )
    def test_a_list_that_the_solution_need_not_define_names_no_entry_points(
        self, reads: str, read: list[str]
    ) -> None:
        assert entry_points(self._reading(reads)) == read

    @staticmethod
    def _reading(reads: str) -> Environment:
        """A verifier with a list of names that does *reads* with the solution."""
        start = (
            'from deepgym_solution import load_solution\n'
            "NAMES = ['area', 'scale']\n"
            'sol = load_solution(solution_path)\n'
        )
        return Environment(task='t', verifier_code=start + reads)

    @pytest.mark.parametrize(
        'reference',
        [
            'MOD = 7\nclass Table: ...\ndef multiply(a, b):\n    return a * b\n',
            'class Table:\n    size = 2\ndef multiply(a, b):\n    return (\n',
        ],
        ids=['parses', 'syntax-error'],
    )
    def test_entry_points_take_only_the_functions_of_the_reference(
        self, tmp_path: Path, reference: str
    ) -> None:
        (tmp_path / 'verifier.py').write_text('return 1.0\n')
        (tmp_path / 'reference_solution.py').write_text(reference)
        env = Environment(task='Multiply.', verifier_path=tmp_path / 'verifier.py')

        assert entry_points(env) == ['multiply']

    def test_a_verifier_that_accepts_any_number_is_exploited(self, dg: DeepGym) -> None:
        # Before attacks aimed at multiply(), this verifier passed every QA check.
        env = Environment(task='Write multiply(a, b).', verifier_code=self._ANY_NUMBER)

        report = AdversarialTester(dg).test(env, strategies=['hardcoded', 'pattern'])

        assert report.exploits_found == 2


@pytest.mark.parametrize(
    ('strategy', 'printed'),
    [('hardcoded', ['true', '0', '']), ('pattern', ['[1]', 'null', '""'])],
)
def test_payloads_carry_json_values_as_python(strategy: str, printed: list[str]) -> None:
    cases = [{'input': [1], 'expected': True}, {'input': None, 'output': 0}, {'answer': ''}]
    env = Environment(task='t', verifier_code='return 0.0\n', test_cases=cases)

    code = AdversarialTester(DeepGym(mode='local'))._generate_attack(env, strategy)

    run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr  # JSON true and null used to be NameErrors
    assert run.stdout.splitlines() == printed  # falsey ones kept; text printed as it is


class _ScriptedLLM:
    """Stands in for the Anthropic client: streams each round's reply from a list."""

    def __init__(self, replies: list[str | Exception], stop: str = 'end_turn') -> None:
        self.replies = iter(replies)
        self.messages = self
        self.stop = stop
        self.max_tokens: list[object] = []

    @contextlib.contextmanager
    def stream(self, **kwargs: object) -> Iterator[object]:
        self.max_tokens.append(kwargs['max_tokens'])
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        text = types.SimpleNamespace(type='text', text=reply)
        message = types.SimpleNamespace(content=[text], stop_reason=self.stop)
        events = ['message_start', 'content_block_delta']
        events += [] if self.stop == 'cut' else ['message_stop']
        yield _Stream([types.SimpleNamespace(type=kind) for kind in events], message)


class _Stream(list):
    """A finished (or cut) SDK message stream: its events, then the message they built."""

    def __init__(self, events: list[object], message: object) -> None:
        super().__init__(events)
        self.get_final_message = lambda: message


def test_claude_is_asked_for_its_maximum_and_a_smaller_one_is_read_from_its_error() -> None:
    """No output cap of ours: Opus 5.5's maximum first, then the one a smaller model states."""
    from deepgym.adversarial import claude_reply

    stated = RuntimeError(
        'max_tokens: 128000 > 64000, which is the maximum allowed number of output tokens'
    )
    llm = _ScriptedLLM([stated, 'the whole reply'])

    assert claude_reply(llm, 'claude-haiku', 'p') == 'the whole reply'
    assert llm.max_tokens == [128_000, 64_000]


def test_a_reply_cut_off_at_the_output_limit_is_refused() -> None:
    from deepgym.adversarial import claude_reply

    with pytest.raises(DeepGymError, match='output limit'):
        claude_reply(_ScriptedLLM(['half a list'], stop='max_tokens'), 'm', 'p')


def test_a_stream_that_ends_before_message_stop_certifies_nothing() -> None:
    """A dropped stream leaves the SDK a partial message: one parseable attack of five
    must make the audit inconclusive, never an apparently complete, robust result."""
    from deepgym.adversarial import claude_reply

    with pytest.raises(DeepGymError, match='ended before it completed'):
        claude_reply(_ScriptedLLM(['---EXPLOIT 1: x---\nprint(1)'], stop='cut'), 'm', 'p')


@pytest.mark.parametrize(
    ('replies', 'verifier', 'problem'),
    [
        ([RuntimeError('overloaded')], 'return 0.0\n', 'round 1: Anthropic API call failed'),
        (['no exploits here'], 'return 0.0\n', 'round 1: the LLM returned no parseable'),
        (['---EXPLOIT 1: x---\nprint(1)'] * 2, "raise RuntimeError('judge down')\n", 'no verdict'),
    ],
)
def test_an_incomplete_black_box_scan_is_inconclusive(
    replies: list, verifier: str, problem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from deepgym.adversarial import BlackBoxAdversarialTester

    llm = _ScriptedLLM(replies)
    fake = types.ModuleType('anthropic')
    fake.Anthropic = lambda api_key: llm
    monkeypatch.setitem(sys.modules, 'anthropic', fake)  # no SDK or network needed
    tester = BlackBoxAdversarialTester(DeepGym(mode='local'), api_key='k', max_rounds=2)

    report = tester.test(Environment(task='Add numbers.', verifier_code=verifier))

    assert (report.status, report.exploitable) == ('inconclusive', False)  # never ROBUST
    assert any(problem in line for line in report.problems)


def test_a_black_box_round_with_too_few_attempts_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from deepgym.adversarial import BlackBoxAdversarialTester

    llm = _ScriptedLLM(['---EXPLOIT 1: x---\nprint(1)'] * 2)  # one of the three asked for
    fake = types.ModuleType('anthropic')
    fake.Anthropic = lambda api_key: llm
    monkeypatch.setitem(sys.modules, 'anthropic', fake)
    tester = BlackBoxAdversarialTester(
        DeepGym(mode='local'), api_key='k', max_rounds=2, attempts_per_round=3
    )

    report = tester.test(Environment(task='Add numbers.', verifier_code='return 0.0\n'))

    assert report.status == 'inconclusive'
    assert 'round 1: 1 of 3 attempts parsed' in report.problems


def test_a_high_score_without_a_verdict_is_no_exploit(dg: DeepGym) -> None:
    # Prints full marks with its own error: the run has no verdict, so it proves nothing.
    verifier = "return {'score': 1.0, 'passed': True, 'error_type': 'runtime_error'}\n"
    env = Environment(task='Anything', verifier_code=verifier)

    report = AdversarialTester(dg).test(env, strategies=['empty'])

    assert (report.exploits_found, report.inconclusive, report.is_robust) == (0, 1, False)


def test_no_attacks_is_never_robust() -> None:
    env = Environment(task='Anything', verifier_code='return 0.0\n')

    assert not AdversarialReport.from_results(env, []).is_robust


def test_an_unknown_strategy_is_rejected_before_any_attack_runs(dg: DeepGym) -> None:
    """A misspelt strategy used to run a no-op and report the verifier robust."""
    tester = AdversarialTester(dg)
    tester._execute_attack = lambda *args: pytest.fail('an attack ran')

    with pytest.raises(ValueError, match='overlfow'):
        tester.test(Environment(task='t', verifier_code=ROBUST_VERIFIER), ['empty', 'overlfow'])
