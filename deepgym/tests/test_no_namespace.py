"""A machine that starts many solutions can run out of namespaces for their sandboxes, since Linux
frees them late. In gVisor two that start at the same moment get in each other's way. That is never
an answer's fault: it starts again, or it gets no verdict."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.judge import RUNTIME_SOURCE, local_isolation_kind
from deepgym.models import Environment, RunResult
from tests.test_one_sandbox import needs_bwrap

_SAID = (
    'bwrap: Creating new namespace failed: nesting depth or /proc/sys/user/max_*_namespaces '
    'exceeded (ENOSPC)'
)
_SAID_TOO = 'bwrap: unshare user ns: No space left on device'
_IN_GVISOR = 'bwrap: loopback: Failed RTM_NEWADDR: No such file or directory'
_FULL_DISK = "bwrap: Can't create file at /tmp/x: No space left on device"

_WAYS = {
    'scripts': 'all(run_solution(path).stdout == "1\\n" for _ in range(4))',
    'a module that ends': 'sum(calls(load_solution(path)) for _ in range(2)) == 0',
}
"""How a verifier can start the answer that it finds at *path* four times or more."""
_ANSWER = 'import os\n\n\ndef f():\n    os._exit(0)\n\n\nif __name__ == "__main__":\n    print(1)\n'

_VERIFIER = """
from deepgym_solution import SolutionError, load_files, load_solution, run_solution

def calls(solution):
    for _ in range(2):  # Each one ends its process, so the next one starts it again.
        try:
            solution.f()
        except SolutionError as exc:
            assert 'exited during the call' in str(exc), exc
    return 0

def verify(path, test_cases_path=None):
    return float({way})
"""

_LAUNCHER = """
def _launch_argv(*args, **options):
    argv = _real_argv(*args, **options)
    with open({log!r}, 'a+') as log:
        log.write(f'{{time.monotonic()}}\\n')
        log.seek(0)
        starts = [float(line) for line in log]
    if {fails}:
        return ['/bin/sh', '-c', 'echo "$0" >&2; exit 1', {said!r}, 'bwrap']
    return argv


def _filter():
    return {filters!r} == 'bwrap' and (_one_sandbox(os.uname().machine) or b'on a Mac')


def _own_process_1():
    return {filters!r} == 'own' and 'import os; os.environ["OWN"] = "1"; ' or ''


if __name__ == '__main__' and"""

Launcher = Callable[..., Callable[[], int]]


@pytest.fixture
def launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Launcher:
    """Have the launcher say *said* and exit whenever *fails* holds of the list of its *starts*, by
    their times. What it returns counts them. *filters* says what keeps an answer from making
    namespaces on this machine: bubblewrap, a filter of its own, or nothing. So that no test takes
    long, a run with a short limit lasts no longer here than three times that."""
    monkeypatch.setattr('deepgym.judge.longest_run', lambda timeout: 3 * timeout)

    def fail(fails: str, said: str = _SAID, filters: str | None = 'bwrap') -> Callable[[], int]:
        log = tmp_path / 'starts'
        source = RUNTIME_SOURCE.replace('def _launch_argv(', 'def _real_argv(')
        ours = _LAUNCHER.format(log=str(log), fails=fails, said=said, filters=filters)
        source = source.replace("\n\nif __name__ == '__main__' and", ours, 1)
        monkeypatch.setattr('deepgym.judge.RUNTIME_SOURCE', source)
        return lambda: len(log.read_text().splitlines())

    return fail


def _run(way: str, answer: str = _ANSWER, timeout: int = 30) -> RunResult:
    env = Environment(task='t', verifier_code=_VERIFIER.format(way=way), timeout=timeout)
    return DeepGym(mode='local').run(env, answer)


@pytest.mark.parametrize('said', [_SAID, _SAID_TOO], ids=['at once', 'in the second step'])
@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_a_start_without_a_namespace_is_made_again(launcher: Launcher, way: str, said: str) -> None:
    starts = launcher('len(starts) in (1, 2, 4, 5, 7)', said)  # The first ones are only a trial.
    result = _run(way)
    assert result.score == 1.0, result
    assert starts() == 5 + 5  # The trial and four of the answer.


@pytest.mark.parametrize('filters', ['bwrap', 'own'])
@pytest.mark.parametrize('last', [0, 3], ids=['before the answer ran', 'after it ran'])
@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_where_none_comes_there_is_no_verdict(
    launcher: Launcher, way: str, last: int, filters: str
) -> None:
    starts = launcher(f'len(starts) > {last}', filters=filters)
    result = _run(way, timeout=1)
    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error'), result
    assert 'NoNamespaceError: could not start the solution: the kernel has no' in result.output
    # Each pause is longer than the last: many runs may wait on one machine.
    assert 3 <= starts() - last < 12


@pytest.mark.parametrize('first', [1, 2, 5], ids=['the trial', 'the first', 'a later one'])
@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_in_gvisor_a_judge_loses_one_start_and_then_makes_the_network(
    launcher: Launcher, way: str, first: int
) -> None:
    """Also if none works ever, as where the container's first process holds the number."""
    starts = launcher(f'len(starts) >= {first} and not _makes_network', _IN_GVISOR)
    result = _run(way)
    assert result.score == 1.0, result
    assert starts() == 5 + 1


@needs_bwrap
@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_bubblewrap_is_told_to_make_no_network_then(launcher: Launcher, way: str) -> None:
    starts = launcher("'--share-net' not in argv", _IN_GVISOR)
    result = _run(way)
    assert result.score == 1.0, result
    assert starts() == 5 + 1


@needs_bwrap
def test_a_kernel_without_namespaces_is_no_reason_to_make_the_network(launcher: Launcher) -> None:
    launcher("'--share-net' in argv or len(starts) in (1, 2, 4)")
    result = _run(_WAYS['scripts'])
    assert result.score == 1.0, result


_LEAVES_MODULES = """
import os

for name in ('_ctypes', 'fcntl', 'os', 'socket', 'struct'):
    with open(f'{name}.py', 'w') as file:
        file.write('raise SystemExit("this is of the answer")')
print(os.getuid())
"""
_TWICE_IN_ONE_FOLDER = """
import os, tempfile
from deepgym_solution import run_solution

def verify(path, test_cases_path=None):
    folder = tempfile.mkdtemp()
    said = [run_solution(path, cwd=folder).stdout for _ in range(2)]
    return {'score': float(said == [f'{os.getuid()}\\n'] * 2), 'details': repr(said)}
"""


@needs_bwrap
def test_what_makes_the_network_loads_nothing_of_the_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It begins outside the sandbox, in the answer's folder. The answer stays the same user."""
    source = RUNTIME_SOURCE.replace('_makes_network = False', '_makes_network = True')
    assert source != RUNTIME_SOURCE
    monkeypatch.setattr('deepgym.judge.RUNTIME_SOURCE', source)
    env = Environment(task='t', verifier_code=_TWICE_IN_ONE_FOLDER)
    result = DeepGym(mode='local').run(env, _LEAVES_MODULES)
    assert result.score == 1.0, result


@pytest.mark.parametrize('said', [_SAID, _IN_GVISOR], ids=['on Linux', 'in gVisor'])
def test_a_trial_without_a_namespace_says_nothing_of_our_own_filter(
    launcher: Launcher, said: str
) -> None:
    launcher('len(starts) == 1', said, filters='own')
    result = _run(_WAYS['scripts'], _ANSWER.replace('print(1)', 'print(os.environ["OWN"])'))
    assert result.score == 1.0, result


@pytest.mark.parametrize('last', [0, 3], ids=['before the answer ran', 'after it ran'])
@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_where_an_answer_can_make_some_it_may_be_why(
    launcher: Launcher, way: str, last: int
) -> None:
    """But its start is tried as often as elsewhere."""
    starts = launcher(f'len(starts) > {last}', filters=None)
    result = _run(way, timeout=1)
    assert (result.score, result.has_verdict) == (0.0, last > 0), result
    assert 'could not start the solution: the kernel has no' in result.output
    assert 3 <= starts() - last < 12


@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_the_time_without_a_namespace_puts_off_the_run(launcher: Launcher, way: str) -> None:
    """Else a right answer runs out of time where the machine had no start for it."""
    launcher('starts[-1] - starts[0] < 4.5')
    result = _run(way, _ANSWER.replace('import os\n', 'import os, time\n\ntime.sleep(0.4)\n'), 4)
    assert result.score == 1.0, result


def test_the_last_start_still_has_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Else it ends as one that was too slow, and once the answer's code has run that scores 0."""
    monkeypatch.setenv('DEEPGYM_STRETCH', '0.75')
    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    monkeypatch.setattr(solution_runtime.os, 'urandom', lambda n: b'\x80' * n)  # 0.1, 0.2, 0.4 s
    left = []

    def start() -> None:
        left.append(0.75 - solution_runtime._clock.put_off())
        raise solution_runtime.NoNamespaceError('none yet')

    with pytest.raises(solution_runtime.NoNamespaceError, match='none yet'):
        solution_runtime._until_it_starts(start)

    assert len(left) == 3 and left[-1] > 0.2


def test_starts_that_wait_at_once_count_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Else an answer that a verifier starts four times at once would get four times the time."""
    monkeypatch.setenv('DEEPGYM_STRETCH', '60')
    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    began = time.monotonic()

    def start(_: int) -> None:
        if time.monotonic() < began + 1:
            raise solution_runtime.NoNamespaceError('none yet')

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: solution_runtime._until_it_starts(lambda: start(n)), range(4)))

    assert 0.5 < solution_runtime._clock.put_off() <= time.monotonic() - began


@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_a_full_disk_stays_the_answers_doing_once_it_ran(launcher: Launcher, way: str) -> None:
    """It can have filled the disk itself."""
    launcher('len(starts) == 3', _FULL_DISK)
    result = _run(way)
    assert (result.score, result.has_verdict) == (0.0, True), result
    said = f'could not start the solution again: the solution process did not start: {_FULL_DISK}'
    assert said in result.output


@pytest.mark.parametrize(
    ('said', 'limit', 'kind'),
    [
        (_SAID, 31801, 'bwrap'),
        (_SAID, 0, 'none'),
        (_SAID_TOO, 31801, 'bwrap'),
        (_SAID_TOO, 0, 'none'),
        (_IN_GVISOR, 31801, 'bwrap'),
        (_IN_GVISOR.replace('No such file or directory', 'Operation not permitted'), 31801, 'none'),
    ],
)
def test_a_program_that_begins_at_such_a_moment_still_has_its_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: str, limit: int, kind: str
) -> None:
    """It asks once, and would run nothing until its end. But where the limit is 0, as on a hardened
    server, each run would wait for a namespace that never comes. On Ubuntu 24.04 AppArmor stops
    bwrap in words much like gVisor's."""
    (bwrap := tmp_path / 'bwrap').write_text(f'#!/bin/sh\necho "{said}" >&2\nexit 1\n')
    bwrap.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path))
    (tmp_path / 'max_mnt_namespaces').write_text('31801\n')
    (tmp_path / 'max_user_namespaces').write_text(f'{limit}\n')
    monkeypatch.setattr('deepgym.judge._LIMITS', tmp_path)
    assert local_isolation_kind.__wrapped__() == kind


def test_an_answer_that_says_the_same_words_is_judged() -> None:
    says = f'import sys\n\nprint({_SAID!r}, file=sys.stderr)\nsys.exit(1)\n'
    result = _run(_WAYS['scripts'], says)
    assert (result.score, result.has_verdict) == (0.0, True), result


@pytest.mark.parametrize('words', [_SAID_TOO, _IN_GVISOR], ids=['on Linux', 'in gVisor'])
def test_a_file_that_the_answer_names_so_is_judged(launcher: Launcher, words: str) -> None:
    """A verifier can take files out of the answer. The system's error has the name that it refuses,
    here one that is too long."""
    launcher('False')
    name = repr(words + 300 * 'x')
    result = _run(f'bool(run_solution(path) and load_files({{{name}: ""}}, {name}))')
    assert (result.score, result.has_verdict) == (0.0, True), result
    assert 'could not start the solution again: ' in result.output


def test_what_a_loaded_answer_prints_goes_nowhere() -> None:
    """Not into the pipe for the launcher's words either, which nobody empties."""
    prints = "print('x' * 1_000_000)\nimport os\nos.write(2, b'x' * 1_000_000)\n"
    result = _run('load_solution(path).f() == 1', f'{prints}\n\ndef f():\n    return 1\n')
    assert result.score == 1.0, result
