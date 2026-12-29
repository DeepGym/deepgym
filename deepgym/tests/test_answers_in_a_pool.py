"""A verifier may ask the answer in processes of its own, as in a pool of them. An error of the
answer's there is its judged 0, as in the verifier itself. A start of it that fails there is not,
nor is a time limit: the machine may be why."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym, judge, solution_runtime
from deepgym.harbor import export_environment
from deepgym.models import Environment, RunResult
from tests.test_harbor_export_bundled import _reward

RIGHT = 'def f():\n    return 1\n'
RAISES = 'def f():\n    raise ValueError("no")\n'
SLOW = 'import time\n\ndef f():\n    time.sleep(9)\n'
_CODE = """
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from deepgym_solution import SolutionError, apply_patch, load_solution, run_solution

context = multiprocessing.get_context({how!r})


def ask(path):
    return load_solution(path).f() == 1


def ask_twice(path):
    return ask(path) and ask(path)


def mend_a_fixture(path):
    return apply_patch('no diff', {{'fixture.py': 'x = 1\\n'}})


def in_a_pool(ask, path):
    with context.Pool(1) as pool:
        return pool.apply(ask, (path,))


def in_an_executor(ask, path):
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        return pool.submit(ask, path).result()

{more}
def verify(path, _=None):
    {check}
"""


def verifier_that(check: str, how: str = 'fork', more: str = '') -> str:
    """The code of a verifier that does a *check* in processes that it makes *how*."""
    return _CODE.format(check=check, how=how, more=more)


def graded(check: str, answer: str, how: str = 'fork', more: str = '', **env: int) -> RunResult:
    code = verifier_that(check, how, more)
    return DeepGym(mode='local').run(
        Environment(name='m', task='t', verifier_code=code, **{'case_timeout': 1} | env), answer
    )


def let_starts_fail(
    monkeypatch: pytest.MonkeyPatch, folder: Path, by: str, works: bool = False
) -> None:
    """Let this be a machine that passes the trial and then starts no answer, but does what *by*
    says. If it still *works*, it starts the first one."""
    first = f'mkdir "$0.once" 2>/dev/null && exec {sys.executable} "$@"\n' if works else ''
    (python := folder / f'python-{works}').write_text(
        f'#!/bin/sh\ncase "$*" in *"-c pass"*) exit;; esac\n{first}{by}\n'
    )
    python.chmod(0o755)
    monkeypatch.setattr(judge, 'local_isolation', lambda *_, **__: {'kind': 'none'})
    monkeypatch.setattr(judge, 'sandbox_python', lambda: str(python))


@pytest.mark.parametrize(
    ('answer', 'error_type'),
    [
        (RIGHT, None),
        (RAISES, 'solution_error'),
        ('import os\n\ndef f():\n    os._exit(3)\n', 'solution_error'),
        ('def f()\n', 'solution_error'),
    ],
    ids=['is right', 'raises', 'ends its process', 'is not Python'],
)
@pytest.mark.parametrize(
    ('pool', 'how'),
    [('in_a_pool', 'fork'), ('in_a_pool', 'spawn'), ('in_an_executor', 'forkserver')],
)
def test_an_answer_that_fails_in_a_pool_gets_its_0(
    pool: str, how: str, answer: str, error_type: str | None
) -> None:
    result = graded(f'return {pool}(ask, path)', answer, how)
    assert result.has_verdict, result.output
    assert (result.score, result.error_type) == (0.0 if error_type else 1.0, error_type)


@pytest.mark.parametrize('limits', [{'case_timeout': 1}, {'timeout': 2, 'case_timeout': 9}])
@pytest.mark.parametrize('ask', ['ask', 'run_solution'])
def test_a_time_limit_counts_only_without_a_pool(ask: str, limits: dict[str, int]) -> None:
    """Its own or that of the run, also for a verifier that catches the error to give a part."""
    slow = f'{SLOW}\nif __name__ == "__main__":\n    f()\n'
    caught = f"""try:
        return in_an_executor({ask}, path)
    except SolutionError:
        return 0.5
"""
    here = graded(f'return {ask}(path)', slow, **limits)
    assert (here.has_verdict, here.error_type) == (True, 'solution_timeout'), here.output
    for check in (f'return in_a_pool({ask}, path)', f'return in_an_executor({ask}, path)', caught):
        there = graded(check, slow, **limits)
        assert not there.has_verdict, there.output


def test_the_error_of_a_time_limit_says_that_the_machine_may_be_why() -> None:
    """So the verifier's crash has no verdict, however the error came to its first process."""
    limit = solution_runtime._marked(TimeoutError, solution_runtime.SolutionTimeoutError)
    assert limit('too slow')._excused and not solution_runtime._marked(TimeoutError)('no')._excused


def test_a_verifier_catches_what_an_answer_did_in_a_pool() -> None:
    check = """try:
        return in_a_pool(ask, path)
    except ValueError as exc:
        return {'score': 0.5, 'details': f'{exc} {isinstance(exc, SolutionError)}'}
"""
    result = graded(check, RAISES)
    assert (result.score, result.output) == (0.5, 'no True')


def test_a_gym_that_was_exported_to_harbor_pays_the_same(tmp_path: Path) -> None:
    (verifier := tmp_path / 'verifier.py').write_text(verifier_that('return in_a_pool(ask, path)'))
    env = Environment(name='m', task='t', verifier_path=verifier)
    for answer, reward in ((RIGHT, 1.0), (RAISES, 0.0)):
        (tmp_path / 'reference_solution.py').write_text(answer)  # which its solve.sh submits
        task = export_environment(env, tmp_path / f'tasks-{reward}')
        assert _reward(task, tmp_path / f'graded-{reward}', solved=True) == reward


def test_a_fault_there_before_anybody_has_the_answer_has_no_verdict() -> None:
    result = graded('return in_a_pool(mend_a_fixture, path)', RIGHT)
    assert (result.has_verdict, result.error_type) == (False, 'runtime_error'), result.output


_OTHER_WAYS = """
import errno, os


def leave(path):
    os._exit(ask(path))


def put(path, queue):
    queue.put(ask(path))


def by_hand(path):
    queue = context.Queue()
    (process := context.Process(target=put, args=(path, queue))).start()
    process.join()
    return queue.get(timeout=1)


def for_a_while(path):
    with context.Pool(1) as pool:
        return pool.apply_async(ask, (path,)).get(timeout=0.5)


def then_none_starts(path):
    in_a_pool(ask, path)
    os.fork = none_left
    return in_a_pool(ask, path)


def none_left():
    raise OSError(errno.EAGAIN, 'no process left')
"""


@pytest.mark.parametrize(
    ('check', 'answer'),
    [
        ('assert in_a_pool(ask, path)', 'def f():\n    return 2\n'),
        ('return in_an_executor(leave, path)', RIGHT),
        ('return by_hand(path)', RAISES),
        ('return for_a_while(path)', SLOW),
        ('return then_none_starts(path)', RIGHT),
    ],
    ids=['an assert', 'a process ends', 'by hand', 'the verifier gives up', 'no process left'],
)
def test_a_crash_that_does_not_say_whose_fault_it_is_has_no_verdict(
    check: str, answer: str
) -> None:
    result = graded(check, answer, more=_OTHER_WAYS)
    assert (result.has_verdict, result.error_type) == (False, 'runtime_error'), result.output


@pytest.mark.parametrize('by', ['exit 1', 'exec sleep 9'], ids=['fails', 'hangs'])
@pytest.mark.parametrize(
    ('works', 'check'),
    [
        (False, 'return in_an_executor(ask, path)'),
        (True, 'return in_an_executor(ask, path) and in_an_executor(ask, path)'),
        (True, 'return in_an_executor(ask_twice, path)'),
    ],
    ids=['the first', 'one after another process had it', 'one after the same process had it'],
)
def test_a_start_that_fails_there_never_counts_against_the_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, works: bool, check: str, by: str
) -> None:
    assert graded(check, RIGHT).score == 1.0
    let_starts_fail(monkeypatch, tmp_path, by, works)
    result = graded(check, RIGHT, timeout=3)
    assert not result.has_verdict, result.output


def test_nor_does_a_kernel_without_a_namespace_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """In the verifier's first process it does, where the answer can have used them up."""

    def start() -> None:
        raise solution_runtime.NoNamespaceError('none left')

    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    monkeypatch.setattr(solution_runtime, '_consulted', True)
    monkeypatch.setattr(solution_runtime, '_filter', lambda: b'')
    with pytest.raises(solution_runtime.SolutionError, match='none left') as raised:
        solution_runtime._until_it_starts(start)
    assert pickle.loads(pickle.dumps(raised.value))._excused


@pytest.mark.parametrize(
    ('kind', 'args'),
    [
        (TimeoutError, ('raised by itself',)),
        (KeyError, ('a',)),
        (FileNotFoundError, (2, 'No such file', 'a.txt')),
        (AttributeError, ('no f',)),
    ],
)
def test_an_error_of_an_answer_stays_the_same_in_another_process(
    kind: type[Exception], args: tuple
) -> None:
    error = solution_runtime._marked(kind)(*args)
    error.seen = 'by a verifier that says more'
    again = pickle.loads(pickle.dumps(error))
    assert type(again) is type(error)
    assert isinstance(again, kind) and isinstance(again, solution_runtime.SolutionError)
    assert (str(again), vars(again)) == (str(error), vars(error))
