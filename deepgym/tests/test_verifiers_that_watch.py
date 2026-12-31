"""A verifier may watch what Python does while the answer works in its process, and may replace
Python's functions. A right answer keeps its 1 then, whatever it prints."""

import sys

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from tests.own_print_support import CASE, NOTE, PASSED, SAY, is_judged, verifier

_COMPILES = 'code, names, seen = compile(open(PATH).read(), PATH, "exec"), {}, []'
_RUNS = 'exec(code, names); right = names["add"](1, 2) == 3'
_PRINTS = 'print({"a": a})'
_BY_THE_BUFFER = 'sys.stdout.buffer.write(b"{}\\n")'


def _answer(prints: str) -> str:
    """A right answer that *prints* 30 times when it is called."""
    does = f'    for _ in range(30): {prints}\n    return a + b\n'
    return f'import io, os, re, sys\ndef add(a, b):\n{does}'


@pytest.mark.parametrize(
    'case', ['pass', f'print({CASE!r})', f'print({CASE!r}, end="")'], ids=['none', 'line', 'text']
)
@pytest.mark.parametrize(
    'prints',
    [
        _PRINTS,
        _BY_THE_BUFFER,
        'os.write(1, b"{}\\n")',
        'sys.stdout = io.TextIOWrapper(sys.stdout.detach())',
    ],
)
def test_an_audit_hook_sees_only_what_the_answer_does(
    local_dg: DeepGym, prints: str, case: str
) -> None:
    code = verifier(
        'script',
        _COMPILES,
        case,
        'sys.addaudithook(lambda event, args: names and seen.append(event))',
        f'print(); names["armed"] = 1; {_RUNS} and set(seen) == {{"exec"}}; names.clear()',
        SAY,
    )
    is_judged(local_dg, code, _answer(prints), noted=case == 'pass')


@pytest.mark.parametrize('prints', [_PRINTS, _BY_THE_BUFFER, 'sys.stdout.flush()'])
@pytest.mark.parametrize(
    'watches',
    [
        'sys.settrace(trace)',
        'sys.setprofile(trace)',
        pytest.param(
            'on = sys.monitoring; on.use_tool_id(4, "t"); on.set_events(4, on.events.LINE); '
            'on.register_callback(4, on.events.LINE, trace)',
            marks=pytest.mark.skipif(sys.version_info < (3, 12), reason='new in Python 3.12'),
        ),
    ],
)
def test_the_answer_has_a_budget_of_steps(local_dg: DeepGym, watches: str, prints: str) -> None:
    code = verifier(
        'script',
        _COMPILES,
        'def trace(*_): seen.append(1); return trace',
        f'{watches}; {_RUNS} and len(seen) < 150; sys.settrace(None); sys.setprofile(None)',
        SAY,
    )
    is_judged(local_dg, code, _answer(prints))


@pytest.mark.parametrize(
    'name',
    [
        'atexit.register',
        'builtins.map',
        'os.fsdecode',
        'os.lstat',
        'os.path.realpath',
        'sys._current_frames',
        'sys._getframe',
    ],
)
def test_a_verifier_may_replace_a_function(local_dg: DeepGym, name: str) -> None:
    code = verifier(
        'script',
        'import atexit, importlib.util, says; from unittest import mock',
        f'{_COMPILES}; spec = importlib.util.spec_from_file_location("answer", PATH)',
        'answer = importlib.util.module_from_spec(spec)',
        f'with mock.patch({name!r}, side_effect=RuntimeError):',
        '    spec.loader.exec_module(answer); open("log", "w").close()',
        '    says.it(answer.add(1, 2) == 3)',
    )
    says = f'import json\ndef it(right): {SAY}\n'
    is_judged(local_dg, code, _answer(_PRINTS), noted=False, **{'says.py': says})


def test_a_support_file_may_replace_a_function_for_a_call(local_dg: DeepGym) -> None:
    calls = """from unittest import mock
def is_right(add):
    with mock.patch('builtins.isinstance'):  # A mock calls it, so each call fails.
        return add(1, 2) == 3
"""
    runs = 'import calls; exec(code, names); right = calls.is_right(names["add"])'
    code = verifier('script', _COMPILES, runs, SAY)
    is_judged(local_dg, code, _answer(_PRINTS), noted=False, **{'calls.py': calls})


@pytest.mark.parametrize(
    'name',
    [
        'warnings',
        pytest.param(
            'weakref',
            marks=pytest.mark.skipif(sys.version_info >= (3, 14), reason='traceback needs it'),
        ),
    ],
)
def test_a_support_file_may_have_the_name_of_a_module(local_dg: DeepGym, name: str) -> None:
    code = f"""import json, sys, {name}
if __name__ == '__main__':
    exec(open(sys.argv[1]).read(), globals())
    {name}.says(add(1, 2) == 3)
"""
    says = f'import json\ndef says(right): {SAY}\n'
    is_judged(local_dg, code, _answer(_PRINTS), noted=False, **{f'{name}.py': says})


def test_an_answer_warns_as_often_as_it_does_without_deepgym(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        f'{_COMPILES}; import warnings',
        'with warnings.catch_warnings(record=True) as seen:',
        f'    warnings.simplefilter("always"); {_RUNS} and len(seen) == 30',
        SAY,
    )
    warns = 'import warnings; warnings.warn("old"); print({"a": re.match("\\d", "1")})'
    is_judged(local_dg, code, _answer(warns), noted=False)


def test_an_answer_imports_no_more_than_it_does_without_deepgym(local_dg: DeepGym) -> None:
    code = f"""import json, sys
if __name__ == '__main__':
    names, before = {{}}, set(sys.modules)
    exec(open(sys.argv[1]).read(), names)
    right = names['add'](1, 2) == 3 and set(sys.modules) == before
    {SAY}
"""
    is_judged(local_dg, code, _answer(_PRINTS), noted=False)


def test_an_answer_may_run_far_down_in_the_verifiers_calls(local_dg: DeepGym) -> None:
    # DeepGym compiles it there too. Until Python 3.11 so long a sum is too much for that.
    code = verifier(
        'script',
        _COMPILES,
        'def down(calls): return down(calls - 1) if calls else exec(code, names)',
        'down(900); right = names["add"](1, 2) == 3',
        SAY,
    )
    answer = f'{_answer(_PRINTS)}total = {"+".join("1" * 999)}\n'
    is_judged(local_dg, code, answer, noted=False)


def test_an_answer_may_print_at_any_depth(local_dg: DeepGym) -> None:
    code = verifier('script', _COMPILES, _RUNS, SAY)
    answer = """import sys, threading
def down(n):
    print({"n": n})
    if n: down(n - 1)
def add(a, b):
    sys.setrecursionlimit(50_000); threading.stack_size(64 << 20)
    thread = threading.Thread(target=down, args=[30_000]); thread.start(); thread.join()
    return a + b
"""
    result = local_dg.run(Environment(task='t', verifier_code=code, timeout=10), answer)
    assert (result.score, result.stderr) == (1.0, '')


def test_the_last_verdict_counts_where_deepgym_does_not_look(local_dg: DeepGym) -> None:
    code = verifier('script', 'sys.addaudithook(lambda *_: None); exec(open(PATH).read(), {})')
    result = local_dg.run(Environment(task='t', verifier_code=code), f'print({PASSED!r})')
    assert (result.score, NOTE in result.stderr) == (1.0, True)
