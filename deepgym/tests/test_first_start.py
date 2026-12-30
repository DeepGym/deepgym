"""A run does not count what goes by while no line of an answer can run: what its judge waited for a
CPU before the first start, and each start of an answer's process. All else counts, so an answer
can't use the time in which its limit stands still."""

from __future__ import annotations

import contextlib
import signal
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.judge import RUNTIME_SOURCE
from deepgym.models import Environment, RunResult

_SLOW_S = 1.3
"""What a start takes on the slow machine of these tests, whose runs have a limit of 1 or 2 s."""

_WAYS = {
    'a module': 'load_solution(path).f() == 1',
    'files': 'load_files({"calc.py": solution_source(path)}, "calc.py").f() == 1',
    'a script': 'run_solution(path).stdout == "1\\n"',
    'a client of a server': 'run_solution(path, loopback_port=8765).stdout == "1\\n"',
    'two at once': 'all(ThreadPoolExecutor().map(lambda _: load_solution(path).f() == 1, "ab"))',
}
"""How a verifier can start the answer that it finds at *path*."""

_RIGHT = 'def f():\n    return 1\n\n\nif __name__ == "__main__":\n    print(f())\n'
_SLEEPS = 'import time\n\ntime.sleep(1.3)\n\n'
_WORKS = 'import time\n\nwhile time.process_time() < 1.3:\n    pass\n\n'


_ASK = """
def ask(path):
    try:
        return load_solution(path).f() == 1
    except BaseException:
        return False
"""


def _env(check: str, timeout: int = 1) -> Environment:
    names = 'SolutionTimeoutError, load_files, load_solution, run_solution, solution_source'
    return Environment(
        task='t',
        verifier_code=(
            f'import multiprocessing, time\nfrom concurrent.futures import ThreadPoolExecutor\n'
            f'from deepgym_solution import {names}\n{_ASK}\n'
            f'def verify(path, test_cases_path=None):\n{check}\n'
        ),
        timeout=timeout,
        case_timeout=timeout,
    )


def _run(env: Environment, answer: str) -> tuple[RunResult, float]:
    start = time.monotonic()
    return DeepGym(mode='local').run(env, answer), time.monotonic() - start


@pytest.fixture
def starts_take(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Have the process of an answer report in so many seconds late, before any line of it runs."""

    def take(seconds: float) -> None:
        source = RUNTIME_SOURCE
        for own in ('    replies.write(_READY)\n', "    'import os, sys; go, fd = "):
            assert source.count(own) == 1
        source = source.replace(
            '    replies.write(_READY)\n', f'    sleep({seconds})\n    replies.write(_READY)\n'
        ).replace(
            "    'import os, sys; go, fd = ",
            f"    'import time; time.sleep({seconds}); import os, sys; go, fd = ",
        )
        monkeypatch.setattr('deepgym.judge.RUNTIME_SOURCE', source)

    return take


@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_a_slow_start_takes_nothing_from_an_answer(
    starts_take: Callable[[float], None], way: str
) -> None:
    starts_take(_SLOW_S)
    result, _ = _run(_env(f'    return {way}'), _RIGHT)
    assert result.score == 1.0, result.stderr


@pytest.mark.parametrize('first', [_SLEEPS, _WORKS], ids=['sleeps', 'works'])
@pytest.mark.parametrize('way', _WAYS.values(), ids=_WAYS)
def test_from_its_first_line_on_the_limit_counts(
    starts_take: Callable[[float], None], way: str, first: str
) -> None:
    starts_take(_SLOW_S)
    result, _ = _run(_env(f'    return {way}'), first + _RIGHT)
    assert (result.score, result.error_type) == (0.0, 'solution_timeout'), result.stderr


@pytest.mark.parametrize('way', ['a module', 'a script'])
def test_an_answer_that_never_reports_in_has_no_verdict(
    starts_take: Callable[[float], None], monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    starts_take(60)
    monkeypatch.setattr('deepgym.judge.longest_run', lambda timeout: timeout + 2)
    result, took = _run(_env(f'    return {_WAYS[way]}'), _RIGHT)
    assert not result.has_verdict
    assert 'the solution process did not start' in result.output + result.stderr
    # A run may be put off by two seconds here. A right answer still has its whole limit then.
    assert took >= 2


_AGAIN = """
    begun, start = 0, time.monotonic()
    solution = {start}
    while time.monotonic() - start < 20:
        try:
            begun += 1
            {call}
        except SolutionTimeoutError:
            return {{'score': 0.0, 'details': f'{{begun}} {{time.monotonic() - start:.1f}}'}}
        except Exception:
            pass
"""


_THREE = 'all(run_solution(path).stdout == "1\\n" for _ in range(3))'


def test_a_later_start_takes_nothing_from_an_answer_either(
    starts_take: Callable[[float], None],
) -> None:
    starts_take(0.5)
    result, _ = _run(_env(f'    return {_THREE}'), _RIGHT)
    assert result.score == 1.0, result.stderr


def test_a_start_counts_if_another_solution_may_be_at_work_meanwhile(
    starts_take: Callable[[float], None],
) -> None:
    """It could go on in a thread of its own."""
    starts_take(0.5)
    result, _ = _run(_env(f'    module = load_solution(path)\n    return {_THREE}'), _RIGHT)
    assert (result.score, result.error_type) == (0.0, 'solution_timeout'), result.stderr


@pytest.mark.parametrize(
    ('start', 'call'),
    [('load_solution(path)', 'solution.f()'), ('None', 'run_solution(path)')],
    ids=['a module', 'a script'],
)
def test_an_answer_that_ends_at_every_call_works_no_longer(
    starts_take: Callable[[float], None], start: str, call: str
) -> None:
    starts_take(0.1)
    # 0.4 s of CPU time. By the clock it would work less on a busy machine, and begin more often.
    works = 'import os, time\n\ndef f():\n    until = time.process_time() + 0.4\n'
    works += '    while time.process_time() < until:\n        pass\n    os._exit(1)\n'
    works += '\n\nif __name__ == "__main__":\n    f()\n'
    result, _ = _run(_env(_AGAIN.format(start=start, call=call), timeout=2), works)
    begun, _ = result.output.split()
    assert int(begun) <= 6  # five times 0.4 s, and one that is cut off


@pytest.mark.parametrize('how', ['fork', 'spawn'])
def test_a_start_counts_if_another_process_of_the_verifier_has_a_solution(
    starts_take: Callable[[float], None], how: str
) -> None:
    """By then the answer is at work. It could keep the CPUs busy, so that the other process starts
    its own one slowly, and win that time."""
    starts_take(_SLOW_S)
    pool = f'multiprocessing.get_context({how!r}).Pool(1)'
    result, _ = _run(
        _env(f'    with {pool} as pool:\n        return pool.apply(ask, (path,))'), _RIGHT
    )
    assert result.score == 1.0, result.stderr
    both = f'    mine = ask(path)\n    with {pool} as pool:\n'
    both += '        return mine and pool.apply(ask, (path,))'
    result, _ = _run(_env(both), _RIGHT)
    assert result.has_verdict and result.score == 0.0


@pytest.mark.parametrize('held_up', [True, False], ids=['waited', 'only slept'])
def test_what_the_judge_waited_before_the_start_does_not_count(
    monkeypatch: pytest.MonkeyPatch, held_up: bool
) -> None:
    waited = f'\n\ndef _judge_waited():\n    return {3.2 if held_up else 0.0}\n'
    monkeypatch.setattr(
        'deepgym.judge.RUNTIME_SOURCE',
        RUNTIME_SOURCE.replace(
            "\n\nif __name__ == '__main__' and", f"{waited}\n\nif __name__ == '__main__' and", 1
        ),
    )
    result, _ = _run(_env(f'    time.sleep(3.2)\n    return {_WAYS["a module"]}', 3), _RIGHT)
    assert (result.score if result.has_verdict else None) == (1.0 if held_up else None)


_NAMES = ['json.py', 'os.py', 'site.py', 'sitecustomize.py', 'usercustomize.py', 'own.pth']


@pytest.mark.parametrize('way', ['a module', 'files', 'a script'])
def test_no_file_of_the_answers_runs_before_it_has_reported_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """Also none that has the name of a module that our own start loads, nor if the judge gets no
    CPU for a while just then."""
    clock = solution_runtime._Clock()
    monkeypatch.setattr(solution_runtime, '_clock', clock)
    real_signal = solution_runtime._start_signal

    @contextlib.contextmanager
    def seen_late() -> Iterator[tuple]:
        with real_signal() as (prefix, fds, up, release):
            yield prefix, fds, lambda wait=0.0: up(wait) and not time.sleep(0.5), release

    monkeypatch.setattr(solution_runtime, '_start_signal', seen_late)
    ran = tmp_path / 'ran'
    says = f'import time; open({str(ran)!r}, "a").write(f"{{time.time()}}\\n")'
    files = {'solution.py': f'{says}\n{_RIGHT}', **dict.fromkeys(_NAMES, says)}
    path = str(tmp_path / 'solution.py')
    for name, text in files.items():
        (tmp_path / name).write_text(text + '\n', encoding='utf-8')

    begun = time.time()
    if way == 'files':
        # Some Pythons load a sitecustomize of their own, and then no answer may bring one.
        files = {name: files[name] for name in ('usercustomize.py', 'own.pth')}
        solution_runtime.load_files({**files, 'calc.py': f'{says}\n{_RIGHT}'}, 'calc.py').f()
    elif way == 'a script':
        solution_runtime.run_solution(path, cwd=str(tmp_path))
    else:
        solution_runtime.load_solution(path).f()

    first = min(map(float, ran.read_text(encoding='utf-8').split()))
    assert first >= begun + clock._idle


@pytest.mark.usefixtures('no_garbage_collection')
@pytest.mark.parametrize('error', [TimeoutError, KeyError])
@pytest.mark.parametrize('way', ['load_solution', 'run_solution'])
def test_a_verifiers_own_alarm_arrives_during_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, way: str, error: type[Exception]
) -> None:
    def ring(number: int, frame: object) -> None:
        raise error('my own limit')

    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    monkeypatch.setattr(solution_runtime, '_preflight_passed', True)
    (never := tmp_path / 'python').write_text('#!/bin/sh\nexec sleep 60\n')
    never.chmod(0o755)
    (path := tmp_path / 'solution.py').write_text(_RIGHT, encoding='utf-8')
    monkeypatch.setenv('DEEPGYM_PYTHON', str(never))
    before = signal.signal(signal.SIGALRM, ring)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.7)
        with pytest.raises(error, match='my own limit') as raised:
            getattr(solution_runtime, way)(str(path))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    assert type(raised.value) is error
