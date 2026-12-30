"""A slow machine, or one short of memory, never fails a good gym. A timeout or a killed verifier
proves nothing about an answer that must pass; an answer that must fail may hang, so there it
stays a judged 0."""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.core import DeepGym, build_batch_result
from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.judge import judges_at_once
from deepgym.models import BatchResult, CaseResult, Environment, RunResult
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.checks import run_verdicts
from deepgym.qa.controls import controls_check
from deepgym.qa.mutants import mutants, mutation_check, run_mutants
from deepgym.qa.outage import QAClient
from deepgym.sandbox import ExecutionResult, build_run_result, judge_verdict, solution_timeout
from deepgym.sandboxes import SandboxTimeoutError
from deepgym.session import LocalBackend, VerifierOutput
from tests.test_qa_no_verdict import _FULL, _LOST, _ZERO, _judged

_ENV = Environment(task='Add up the ledger.', verifier_code='return 0.0')
_HALF = _judged(0.5)


def _result(end: ExecutionResult) -> RunResult:
    return build_run_result(end.verifier_result, 0, 'stand-in', exit_code=end.exit_code)


def _ended(exit_code: int) -> RunResult:
    """The result of a judge that ended with *exit_code* once it had read the answer."""
    return _result(judge_verdict('read\n', '', exit_code, 'read'))


_SLOW = _result(solution_timeout(30))
_KILLED = _ended(137)


def slow_from(monkeypatch: pytest.MonkeyPatch, first: int) -> Iterator[int]:
    """Make each session verifier run from the *first* on run out of time before it reads
    anything, as a backend reports it when the machine is slow. Returns the count of runs."""
    verify, runs = LocalBackend.verify, count(1)

    def late(
        backend: LocalBackend, code: str, timeout: int, env: dict[str, str] | None = None
    ) -> VerifierOutput:
        if next(runs) < first:
            return verify(backend, code, timeout, env)
        mark = re.search('[0-9a-f]{32}', code)
        assert mark is not None
        raise SandboxTimeoutError(f'command exceeded {timeout}s', f'\n{mark[0]}:start\n')

    monkeypatch.setattr(LocalBackend, 'verify', late)
    return runs


@pytest.mark.parametrize('first', [2, 3], ids=['after one reference run', 'after both'])
def test_a_gym_on_a_sandbox_that_turns_slow_never_fails(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, first: int
) -> None:
    gym = scaffold('gym', 'multi-turn', tmp_path)
    right = gym / 'controls' / 'must_pass' / 'reference.json'
    right.parent.mkdir()
    right.write_text((gym / 'reference_actions.json').read_text(encoding='utf-8'))
    runs = slow_from(monkeypatch, first)

    report = run_qa(gym, local_dg, QAOptions(reruns=1))

    checks = {check.name: check for check in report.checks}
    assert next(runs) > first and report.status == 'inconclusive'
    assert checks['reference_passes'].status == 'pass'
    assert not [check for check in report.checks if check.status == 'fail']
    late = 'or the verifier did before it was seen to read the answer, so nothing was judged'
    assert late in checks['empty_fails'].details and late in checks['controls'].details


def give_calls_a_second(gym: Path) -> None:
    """Have *gym*, as ``deepgym new`` wrote it, grade two inputs and give each call 1 s."""
    (gym / 'variants.py').write_text("def generate(seed, count):\n    return ['0.29', '42']\n")
    verifier = gym / 'verifier.py'
    limit = "import os\nos.environ['DEEPGYM_CASE_TIMEOUT'] = '1'\n"
    verifier.write_text(limit + verifier.read_text(encoding='utf-8'), encoding='utf-8')


_HANGS = "amount.strip() == '42' and __import__('time').sleep(9)"


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize(
    ('fault', 'status'),
    [
        (_HANGS, 'inconclusive'),
        # It raised on the input before that one, or raised a TimeoutError of its own: a bug.
        (f"amount.strip() == '0.29' and 1 / 0 or {_HANGS}", 'fail'),
        ("amount.strip() == '42' and (_ for _ in ()).throw(TimeoutError('its own'))", 'fail'),
    ],
    ids=['one slow call', 'raises before it', 'raises a timeout'],
)
def test_a_new_gym_tells_a_slow_reference_from_a_broken_one(
    tmp_path: Path, local_dg: DeepGym, kind: str, fault: str, status: str
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    give_calls_a_second(gym)
    (reference,) = gym.glob('reference_*')
    spoiled, calls = re.subn(
        r'(Decimal\(|text = )amount\.',
        lambda found: f'{found[1]}({fault} or amount).',
        reference.read_text(encoding='utf-8'),
    )
    reference.write_text(spoiled, encoding='utf-8')

    report = run_qa(gym, local_dg, QAOptions(reruns=0))

    checks = {check.name: check for check in report.checks}
    assert (calls, report.status) == (1, status), report.checks
    assert checks['reference_passes'].status == status
    slow = 'It ended with solution_timeout' in checks['reference_passes'].details
    assert slow == (status == 'inconclusive')


@pytest.mark.parametrize(
    ('runs', 'reference', 'deterministic'),
    [
        # Neither a fail nor a pass, wherever it comes.
        ([_LOST, _SLOW, _FULL, _FULL], 'inconclusive', 'inconclusive'),
        ([_LOST, _KILLED, _FULL, _FULL], 'inconclusive', 'inconclusive'),
        ([_SLOW, _FULL], 'inconclusive', 'inconclusive'),
        ([_KILLED, _FULL], 'inconclusive', 'inconclusive'),
        ([_FULL, _SLOW], 'pass', 'inconclusive'),
        ([_FULL, _ended(-9)], 'pass', 'inconclusive'),
        ([_SLOW, _SLOW], 'inconclusive', 'inconclusive'),
        # A run that was judged on its answer still decides.
        ([_SLOW, _HALF], 'fail', 'inconclusive'),
        ([_KILLED, _FULL, _ZERO], 'fail', 'fail'),
        # A verifier that ended by itself, with a code that no signal gives, was judged.
        ([_ended(3), _FULL], 'fail', 'fail'),
        ([_ended(255), _FULL], 'fail', 'fail'),
    ],
)
def test_a_reference_that_a_slow_machine_stopped_proves_nothing(
    runs: list[RunResult], reference: str, deterministic: str
) -> None:
    passes, same, empty = run_verdicts([*runs, _ZERO], runs=len(runs))

    assert (passes.status, same.status, empty.status) == (reference, deterministic, 'pass')


_REASONS = [
    pytest.param(_SLOW, 'solution_timeout, which a slow machine can cause too', id='timeout'),
    pytest.param(
        _KILLED, 'killed (exit 137), which a machine short of memory can cause too', id='killed'
    ),
]


@pytest.mark.parametrize(('stopped', 'named'), _REASONS)
def test_the_reason_names_what_stopped_the_reference(stopped: RunResult, named: str) -> None:
    passes, same, _ = run_verdicts([stopped, _FULL, _ZERO], runs=2)

    assert named in passes.details and named in same.details


@pytest.mark.parametrize(('stopped', 'named'), _REASONS)
@pytest.mark.parametrize(
    ('kind', 'judged', 'status'),
    [('must_pass', _FULL, 'inconclusive'), ('must_fail', _ZERO, 'pass')],
)
def test_only_a_control_that_must_fail_may_hang(
    tmp_path: Path,
    local_dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    judged: RunResult,
    status: str,
    stopped: RunResult,
    named: str,
) -> None:
    control = tmp_path / 'controls' / kind / 'answer.py'
    control.parent.mkdir(parents=True)
    control.write_text('the answer')
    monkeypatch.setattr(
        local_dg, 'run_batch', lambda env, answers: build_batch_result([judged, stopped], 0)
    )

    check = controls_check(_ENV, tmp_path, local_dg, runs=2)

    assert check is not None and check.status == status, check.details
    if status == 'inconclusive':
        assert '1 of 2 runs not counted, the first got no verdict: It' in check.details
        assert named in check.details and stopped.output in check.details


def test_a_shortcut_may_keep_the_timeout_of_the_starting_state(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It changes one case and leaves the untouched program's hang in another: still a grade."""
    shortcut = tmp_path / 'controls' / 'must_zero' / 'shortcut.py'
    shortcut.parent.mkdir(parents=True)
    shortcut.write_text('the shortcut')
    hang = CaseResult(id='b', passed=False, error='timed out')

    def run_batch(env: Environment, answers: list[str]) -> BatchResult:
        shown = [CaseResult(id='a', passed=False, actual_summary=f'got {a}') for a in answers]
        graded = [_SLOW.model_copy(update={'cases': [case, hang]}) for case in shown]
        return build_batch_result(graded, 0)

    monkeypatch.setattr(local_dg, 'run_batch', run_batch)

    check = controls_check(_ENV, tmp_path, local_dg, runs=2, require_must_zero=True)

    assert check is not None and check.status == 'pass', check.details


@pytest.mark.parametrize('stopped', [_SLOW, _KILLED], ids=['timeout', 'killed'])
def test_an_empty_answer_that_hangs_earns_nothing(stopped: RunResult) -> None:
    passes, _, empty = run_verdicts([_FULL, stopped], runs=1)

    assert (passes.status, empty.status, empty.score) == ('pass', 'pass', 0)


@pytest.mark.parametrize('stopped', [_SLOW, _KILLED], ids=['timeout', 'killed'])
def test_a_mutant_that_hangs_is_caught(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, stopped: RunResult
) -> None:
    reference = 'def f(x):\n    return x + 1\n'
    grades = {reference: _FULL, **{mutant.source: stopped for mutant in mutants(reference)}}
    monkeypatch.setattr('deepgym.qa.mutants.mutation_runner', lambda dg, name: dg)
    monkeypatch.setattr(local_dg, 'run', lambda env, answer, **kwargs: grades[answer])

    check = mutation_check(_ENV, reference, local_dg)

    assert (check.status, check.details) == (
        'pass',
        'mutation score 4/4 (100%) of 4 mutants in local mode',
    )


@pytest.mark.parametrize(('cpus', 'most'), [(1, 2), (3, 6), (64, 10)])
def test_qa_has_at_most_two_runs_for_each_cpu_going_at_once(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, cpus: int, most: int
) -> None:
    reference = 'def f(x):\n    return x + 1\n'
    asked = []

    def run_batch(env: Environment, outputs: list[str], max_parallel: int) -> BatchResult:
        asked.append(max_parallel)
        grades = [_FULL if output == reference else _SLOW for output in outputs]
        return build_batch_result(grades, 0.0)

    monkeypatch.setattr('os.sched_getaffinity', lambda pid: {*range(cpus)}, raising=False)
    monkeypatch.setattr('deepgym.solution_runtime._CPU_QUOTA', tmp_path / 'no container')
    monkeypatch.setattr('deepgym.qa.mutants.mutation_runner', lambda dg, name: dg)
    monkeypatch.setattr(local_dg, 'run_batch', run_batch)

    QAClient(local_dg).run_batch(_ENV, [reference])
    assert mutation_check(_ENV, reference, local_dg).status == 'pass'

    assert asked == [most, min(most, 4)]


@pytest.mark.parametrize(
    ('said', 'most'),
    [
        ('100000 100000', 2),
        ('150000 100000', 3),
        ('5000 100000', 1),
        ('600000 100000', 8),  # more than the machine has, as Kubernetes allows
        ('max 100000', 8),
        (None, 8),
    ],
)
def test_a_container_has_as_many_cpus_as_its_limit_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str | None, most: int
) -> None:
    if said:
        (tmp_path / 'cpu.max').write_text(f'{said}\n')
    monkeypatch.setattr('deepgym.solution_runtime._CPU_QUOTA', tmp_path / 'cpu.max')
    monkeypatch.setattr('os.sched_getaffinity', lambda pid: {*range(4)}, raising=False)
    assert judges_at_once(10) == most


def test_sandboxes_do_not_run_on_the_cpus_of_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []

    def run_batch(env: Environment, outputs: list[str], **options: int) -> BatchResult:
        asked.append(options)
        return build_batch_result([_FULL], 0.0)

    monkeypatch.setattr('os.sched_getaffinity', lambda pid: {0}, raising=False)
    dg = SimpleNamespace(backend='docker', run_batch=run_batch)

    QAClient(dg).run_batch(_ENV, ['answer'])
    run_mutants(_ENV, ['answer'], dg)

    assert asked == [{}, {'max_parallel': 4}]
