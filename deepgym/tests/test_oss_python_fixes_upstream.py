"""The upstream tests that the bug-fix gyms run as required cases. A right answer passes them on any
machine, and a wrong one fails them in every run."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import Environment, load_environment, solution_runtime
from deepgym.registry import environment_dir, load_suite

_EACH_GYM = pytest.mark.parametrize('env', load_suite('oss_python_fixes'), ids=lambda env: env.name)


def _run_beside_adapter(script: str, argument: int, env: Environment, folder: Path) -> object:
    """What *script* prints as JSON in a *folder* with *env*'s adapter and its repaired checkout."""
    fixture = json.loads(env.support_files['fixture.json'])
    files = {path: env.support_files[name] for path, name in fixture['source_files'].items()}
    files.update(solution_runtime.apply_patch(env.reference_solution, files))
    files['adapter.py'] = fixture['adapter']
    for path, text in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text, encoding='utf-8')
    argv = [sys.executable, '-I', '-c', _START + script, str(argument)]
    done = subprocess.run(argv, cwd=folder, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


_START = """
import json, runpy, sys
sys.path.insert(0, '.')
import more_itertools as mi
observe, argument = runpy.run_path('adapter.py')['observe'], int(sys.argv[1])
"""


def _case(env: Environment, test: str) -> int:
    """The input of the case that runs the upstream *test*."""
    cases = json.loads(env.support_files['fixture.json'])['cases']
    (found,) = [case['input'] for case in cases if case['id'].rsplit('-', 1)[0] == test]
    return found


_DRAWS_AFTER_CASE = """
import random
states = []
for seed in (1, 2):
    random.seed(seed)
    assert observe(argument) == 'passed'
    states.append(random.getstate())
print(json.dumps(states[0] == states[1]))
"""


@_EACH_GYM
def test_upstream_tests_draw_the_same_numbers_every_run(env: Environment, tmp_path: Path) -> None:
    # A statistical upstream test fails for some draws (about 1 in 10,000), so its draws
    # must not depend on the grading process or on the cases run before it.
    case = _case(env, 'SampleTests.test_invariance_under_permutations_unweighted')
    assert _run_beside_adapter(_DRAWS_AFTER_CASE, case, env, tmp_path) is True


def test_load_dependent_upstream_tests_are_left_out_with_a_reason() -> None:
    # Each passes or fails with machine load: a 0.1-0.2 s wall-clock window or a race with
    # a worker thread. Required, they scored a correct answer 0 at random. Each maps to a
    # test of its class that still runs.
    left_out = {
        'CallbackIterTests.test_abort': 'CallbackIterTests.test_partial_consumption',
        'CallbackIterTests.test_exception': 'CallbackIterTests.test_no_result',
        'TimeLimitedTests.test_basic': 'TimeLimitedTests.test_complete',
    }
    for env in load_suite('oss_python_fixes'):
        folder = environment_dir(f'oss_python_fixes/{env.name}')
        assert folder is not None
        provenance = json.loads((folder / 'provenance.json').read_text(encoding='utf-8'))
        graded = {case_id.rsplit('-', 1)[0] for case_id in provenance['case_ids']}
        for test, kept in left_out.items():
            if kept in graded:
                assert test not in graded and provenance['upstream_exclusions'][test]


_CPU_SECONDS = """
import time
spent = []
for case in range(argument):
    before = time.process_time()
    observe(case)
    spent.append(time.process_time() - before)
print(json.dumps(spent))
"""


@_EACH_GYM
def test_no_case_of_a_right_answer_comes_near_its_limit(env: Environment, tmp_path: Path) -> None:
    # In CPU seconds, so that a busy machine does not decide it. Upstream's own number of rounds
    # took up to 23 s on Linux with several free CPUs, past the limit of 10 s.
    cases = json.loads(env.support_files['fixture.json'])['cases']

    spent = _run_beside_adapter(_CPU_SECONDS, len(cases), env, tmp_path)

    assert max(spent) < env.case_timeout / 5
    # So an answer that hangs in two hidden cases keeps its credit for the rest.
    assert sum(spent) + 2 * env.case_timeout < env.timeout / 2


_SERIALIZE = 'TestSerialize.test_concurrent_calls'
_TEE = 'TestConcurrentTee.test_concurrent_consumers'
_WRONG_LOCKS = Path(__file__).with_name('fixtures') / 'wrong_locks.py'
_VERSIONS = [
    node.name
    for node in ast.parse(_WRONG_LOCKS.read_text(encoding='utf-8')).body
    if isinstance(node, ast.FunctionDef) and node.name != 'put_in_place'
]
_OUTCOMES = """
def outcome():
    try:
        return observe(argument)
    except AssertionError as exc:
        return str(exc)
print(json.dumps([outcome() for _ in range(5)]))
"""
_MACHINES = {
    'free': '',
    # The first of the 20 threads could be done before the second one began.
    'busy': """
import itertools, threading, time
start, number = threading.Thread.start, itertools.count()
def late(thread):
    time.sleep(0.5 * (next(number) % 20 == 1))
    start(thread)
threading.Thread.start = late
""",
}
_ON_EACH_MACHINE = pytest.mark.parametrize('machine', _MACHINES.values(), ids=_MACHINES)


@_ON_EACH_MACHINE
@pytest.mark.parametrize('test', [_SERIALIZE, _TEE])
@pytest.mark.parametrize('name', ['empty_range', 'inexact_range', 'range_equality'])
def test_a_right_answer_passes_the_lock_tests_and_one_without_a_lock_never_does(
    tmp_path: Path, name: str, test: str, machine: str
) -> None:
    env = load_environment(f'oss_python_fixes/{name}')
    case = _case(env, test)
    no_lock = 'import contextlib\nmi.more.Lock = contextlib.nullcontext\n'

    outcomes = machine + _OUTCOMES
    assert _run_beside_adapter(outcomes, case, env, tmp_path) == ['passed'] * 5
    assert 'passed' not in _run_beside_adapter(no_lock + outcomes, case, env, tmp_path)


@_ON_EACH_MACHINE
@pytest.mark.parametrize('version', _VERSIONS)
def test_a_lock_that_does_not_hold_fails_in_every_run(
    tmp_path: Path, version: str, machine: str
) -> None:
    env = load_environment('oss_python_fixes/range_equality')
    case = _case(env, _TEE if version.startswith('tee_') else _SERIALIZE)
    change = (
        f'exec(open({str(_WRONG_LOCKS)!r}).read(), vars(mi.more))\n'
        f'mi.more.put_in_place({version!r}, mi.more)\n'
    )
    assert 'passed' not in _run_beside_adapter(change + machine + _OUTCOMES, case, env, tmp_path)


_SLOWDOWN = """
import time

def quick():
    spent = []
    for _ in range(5):
        before = time.process_time()
        observe(argument)
        spent.append(time.process_time() - before)
    return min(spent)

before = quick()
for case in {locked}:
    observe(case)
print(json.dumps(quick() / before))
"""


@pytest.mark.parametrize('name', ['empty_range', 'inexact_range', 'range_equality'])
def test_the_lock_tests_do_not_slow_down_the_cases_after_them(tmp_path: Path, name: str) -> None:
    # On Python 3.12, a thread that ends with a trace function set does: this case took five times
    # as long then, and a whole run four times. Later versions lose less than this test sees.
    env = load_environment(f'oss_python_fixes/{name}')
    case = _case(env, 'InterleaveEvenlyTests.test_many_iters')
    script = _SLOWDOWN.format(locked=[_case(env, _SERIALIZE), _case(env, _TEE)])
    assert _run_beside_adapter(script, case, env, tmp_path) < 3


_LENGTHS = """
dft, lengths = mi.dft, set()
mi.dft = lambda xarr: [lengths.add(len(xarr)), dft(xarr)][1]
assert observe(argument) == 'passed'
print(json.dumps(sorted(lengths)))
"""


def test_the_round_trip_test_draws_every_length_in_fewer_rounds(tmp_path: Path) -> None:
    env = load_environment('oss_python_fixes/distinct_permutations')
    case = _case(env, 'DiscreteFourierTransformTests.test_roundtrip')
    lengths = _run_beside_adapter(_LENGTHS, case, env, tmp_path)
    assert lengths == list(range(35))
