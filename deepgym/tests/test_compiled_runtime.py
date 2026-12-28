"""The processes of a local run load the runtime compiled. That lies where no answer can write, each
process that grades makes it anew from its own source, and no answer or verifier notices it."""

from __future__ import annotations

import marshal
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import CodeType
from typing import Any

import pytest

from deepgym import DeepGym, judge
from deepgym.judge import ALLOW_UNSANDBOXED_ENV, RUNTIME_FILE, RUNTIME_SOURCE, local_isolation_kind
from deepgym.models import Environment, RunResult

pytestmark = pytest.mark.skipif(
    local_isolation_kind() == 'none', reason='no sandbox-exec or bwrap on this machine'
)

_VERIFIER = """
import os
import time
from importlib.util import cache_from_source
from pathlib import Path

import deepgym_solution
from deepgym_solution import load_solution, run_solution


def verify(path, test_cases_path=None):
    runtime = Path(os.environ['DEEPGYM_RUNTIME']).parent
{check}
"""


def _env(check: str) -> Environment:
    lines = '\n'.join(f'    {line}' for line in check.strip().splitlines())
    return Environment(task='t', verifier_code=_VERIFIER.format(check=lines))


def _run(check: str, answer: str) -> RunResult:
    return DeepGym(mode='local').run(_env(check), answer)


_REPLACES = """
from pathlib import Path

runtime = Path(__file__).parents[1] / 'runtime'


def works(change, *args):
    try:
        change(*args)
    except OSError:
        return False
    return True


def f():
    cache = runtime / '__pycache__'
    files = [runtime / 'deepgym_solution.py', *cache.iterdir()]
    tries = [(change, *args) for file in files for change, *args in (
        (file.chmod, 0o777), (file.write_bytes, b'x'), (file.rename, 'mine'), (file.unlink,))]
    tries += [((cache / 'new.pyc').write_bytes, b'x'), (cache.rename, runtime / 'other')]
    return len(files), sum(works(*one) for one in tries)


if __name__ == '__main__':
    print(*f())
"""


def test_no_answer_can_replace_what_the_next_process_loads() -> None:
    result = _run(
        """
before = {file: file.read_bytes() for file in runtime.rglob('*') if file.is_file()}
assert len(before) == 2
for _ in range(2):
    assert load_solution(path).f() == (2, 0)
    assert run_solution(path).stdout == '2 0\\n'
return float(all(file.read_bytes() == was for file, was in before.items()))
""",
        _REPLACES,
    )
    assert result.score == 1.0, result.output + result.stderr


_MARKS = """
MARK = True
if sys.argv[1:2] == ['--forward']:
    print('marked', file=sys.stderr)
if sys.argv[1:2] == ['--watch']:
    open(os.path.join(os.path.dirname(__file__), 'watched'), 'x').close()
"""
_MARKED = marshal.dumps(compile(RUNTIME_SOURCE + _MARKS, RUNTIME_FILE, 'exec'))
"""The runtime, but one can tell that it is not the one that lies beside it as source."""

_SEES = """
import __main__


def f():
    return hasattr(__main__, 'MARK')


if __name__ == '__main__':
    print('ran')
"""


def _lies_there(monkeypatch: pytest.MonkeyPatch, change: Callable[[bytes], bytes]) -> None:
    """Have the marked runtime lie there compiled, behind our own head after this *change*."""
    ours = judge._compiled(RUNTIME_SOURCE)[:16]
    monkeypatch.setattr(judge, '_compiled', lambda source: change(ours) + _MARKED)


def test_each_process_of_a_run_loads_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _lies_there(monkeypatch, lambda ours: ours)
    result = _run(
        """
assert hasattr(deepgym_solution, 'MARK') and load_solution(path).f()
if deepgym_solution._isolation()['kind'] == 'bwrap':
    assert run_solution(path, loopback_port=8765).stderr == 'marked\\n'
for _ in range(1000):  # it starts beside the others
    if (runtime / 'watched').exists():
        return 1.0
    time.sleep(0.01)
return 0.0
""",
        _SEES,
    )
    assert result.score == 1.0, result.output + result.stderr


@pytest.mark.parametrize(
    'change',
    [lambda ours: b'\0\0' + ours[2:], lambda ours: ours[:8] + bytes(8), lambda ours: b''],
    ids=['another Python', 'another source', 'no head'],
)
def test_what_does_not_fit_is_left_and_the_source_loaded_without_a_word(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[bytes], bytes]
) -> None:
    _lies_there(monkeypatch, change)
    result = _run(
        """
assert not hasattr(deepgym_solution, 'MARK') and not load_solution(path).f()
done = run_solution(path, loopback_port=8765)
return float((done.stdout, done.stderr) == ('ran\\n', ''))
""",
        _SEES,
    )
    assert (result.score, result.stderr) == (1.0, ''), result.output


def test_without_a_sandbox_none_lies_there_and_none_is_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The answer could have put it there."""
    planted = tmp_path / 'planted'
    planted.write_bytes(judge._compiled(RUNTIME_SOURCE)[:16] + _MARKED)
    monkeypatch.setattr(judge, 'local_isolation_kind', lambda: 'none')
    monkeypatch.setenv(ALLOW_UNSANDBOXED_ENV, '1')
    result = _run(
        f"""
assert [file.name for file in runtime.rglob('*')] == ['deepgym_solution.py']
there = Path(cache_from_source(runtime / 'deepgym_solution.py'))
there.parent.mkdir()
there.write_bytes(Path({str(planted)!r}).read_bytes())
return float(not load_solution(path).f())
""",
        _SEES,
    )
    assert result.score == 1.0, result.output + result.stderr


def test_of_many_runs_that_begin_at_once_one_compiles_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slowly(*args: Any, **options: Any) -> CodeType:
        time.sleep(0.1)
        return compile(*args, **options)

    monkeypatch.setattr(judge, 'compile', slowly, raising=False)
    judge._compiled.cache_clear()
    folders = [tmp_path / str(run) for run in range(16)]
    for folder in folders:
        folder.mkdir()
    with ThreadPoolExecutor(len(folders)) as runs:
        list(runs.map(lambda folder: judge._write_compiled(str(folder)), folders))
    assert judge._compiled.cache_info().misses == 1
    assert len({file.read_bytes() for file in tmp_path.rglob('*.pyc')}) == 1


_LOOKS = """
import sys
import time

import __main__


def deep(n):
    return n and 1 + deep(n - 1)


def f():
    most = 0
    try:
        while True:
            most = deep(most) + 1
    except RecursionError:
        pass
    names = '__name__', '__file__', '__doc__', '__spec__'
    main = [str(getattr(__main__, name)) for name in names] + [type(__main__.__loader__).__name__]
    # From 3.13 on, a Python that is given its code with -c loads linecache by itself.
    modules = sorted({name.split('.')[0] for name in sys.modules} - {'linecache'})
    return [most, sys.argv, sys.path, str(sys.flags), sys.getrecursionlimit(), main, modules]


def fails():
    raise ValueError('no')


if __name__ == '__main__':
    time.sleep(9)
"""


@pytest.mark.parametrize(
    'check',
    [
        "return {'score': 1.0, 'details': str(load_solution(path).f())}",
        'load_solution(path).f(object())',
        'load_solution(path).fails()',
        'load_solution(path).missing()',
        'run_solution(path, timeout=-1)',
        "deepgym_solution.apply_patch('no patch', {})",
    ],
    ids=['works', 'a wrong call', 'raises', 'missing', 'no time', 'no patch'],
)
def test_no_answer_and_no_traceback_shows_it(monkeypatch: pytest.MonkeyPatch, check: str) -> None:
    def seen() -> tuple[float | None, str, str]:
        result = _run(check, _LOOKS)
        own = r'/\S*?/tmp\w+/|deepgym_run_\w+|The call had .*'  # folders and seconds of this run
        return result.score, *(re.sub(own, '', x) for x in (result.output, result.stderr))

    compiled = seen()
    monkeypatch.setattr(judge, '_write_compiled', lambda *folders: {})
    assert compiled == seen()
