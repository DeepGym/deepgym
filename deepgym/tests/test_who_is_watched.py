"""QA asks the runtime which files of an answer ran. An ordinary run watches nothing, as that would
take an answer with many calls ten times as long, and an answer that profiles itself still can."""

from __future__ import annotations

import json
import sys
from difflib import unified_diff

import pytest

from deepgym import DeepGym
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from deepgym.qa.patch_reference import ran_target, watching
from deepgym.solution_runtime import file_witness_id

_MONITORS = sys.version_info >= (3, 12)
_MONITORING = pytest.mark.skipif(not _MONITORS, reason='sys.monitoring is new in Python 3.12')
_HEAD = """
import json, os, tempfile
from deepgym_solution import apply_patch, load_files, load_solution, run_solution, solution_source
B = ''
"""
_LOADED = "load_files({'a.py': solution_source(solution_path), 'b.py': B}, 'a.py')"
_FILES = f'got = {_LOADED}.answer()'
_PATCH = "files = apply_patch(solution_source(solution_path), {'a.py': '# empty\\n'})\n"
_FOLDER = """
with tempfile.TemporaryDirectory() as work:
    os.chmod(work, 0o777)
    with open(f'{work}/a.py', 'w') as file:
        file.write(files['a.py'])
    got = json.loads(run_solution(f'{work}/a.py', cwd=work).stdout)
"""
_ONE_ANSWER = {
    'load_solution': 'got = load_solution(solution_path).answer()',
    'load_files': _FILES,
    'run_solution': 'got = json.loads(run_solution(solution_path).stdout)',
    'patch': f"{_PATCH}got = load_files(files, 'a.py').answer()",
    'patch-script': _PATCH + _FOLDER,
}
_SESSION = {
    'session': "got = load_solution('a.py').answer()",
    'session-files': "got = load_files({'a.py': open('a.py').read()}, 'a.py').answer()",
    'session-script': "got = json.loads(run_solution('a.py').stdout)",
}
_AS_A_SCRIPT = "\nif __name__ == '__main__':\n    import json\n    print(json.dumps(answer()))\n"
_GRADE = "{'score': 1.0, 'passed': True, 'details': json.dumps(got)}"


def _ordinary(dg: DeepGym, way: str, answer: str) -> RunResult:
    """Run *answer* as anybody does. ``output`` is what its ``answer()`` returned."""
    answer += _AS_A_SCRIPT
    if way in _SESSION:
        code = f'{_HEAD}{_SESSION[way]}\nprint(json.dumps({_GRADE}))\n'
        write = Action(action_type='write_file', path='a.py', content=answer)
        plan = iter([write, Action(action_type='done')])
        env = MultiTurnEnvironment(task='t', final_verifier_code=code)
        watching(env)  # QA asks with a copy, and the gym itself stays as it was.
        return dg.run_episode(env, lambda _: next(plan))[1]
    return dg.run(_gym(_ONE_ANSWER[way]), _patch(answer) if way.startswith('patch') else answer)


def _patch(text: str, name: str = 'a.py') -> str:
    """A diff that puts *text* into the empty file *name*."""
    lines = text.splitlines(keepends=True)
    return ''.join(unified_diff(['# empty\n'], lines, f'a/{name}', f'b/{name}'))


def _gym(lines: str) -> Environment:
    return Environment(task='t', verifier_code=f'{_HEAD}{lines}\nreturn {_GRADE}\n')


def _ran(result: RunResult, name: str, source: str) -> bool:
    return ran_target(result, {file_witness_id(name, source.encode())})


@pytest.mark.parametrize('way', [*_ONE_ANSWER, *_SESSION])
def test_an_ordinary_run_watches_nothing(local_dg: DeepGym, way: str) -> None:
    looks = """
import sys
def answer():
    monitoring = getattr(sys, 'monitoring', None)
    tools = [monitoring and monitoring.get_tool(number) for number in range(6)]
    return [sys.getprofile() is None, sys.gettrace() is None, not any(tools)]
"""
    result = _ordinary(local_dg, way, looks)

    assert (result.output, result.stderr) == ('[true, true, true]', '')


_FIB = 'def fib(n): return n if n < 2 else fib(n - 1) + fib(n - 2)\n'
_PROFILES_A_CALL = """
import cProfile, pstats
def answer():
    with cProfile.Profile() as profile:
        fib(10)
    return sum(row[1] for key, row in pstats.Stats(profile).stats.items() if key[2] == 'fib')
"""
_PROFILES_FROM_ITS_IMPORT_ON = """
import sys
seen = []
sys.setprofile(lambda frame, event, arg: seen.append((event, frame.f_code.co_name)))
def answer():
    fib(10)
    return seen.count(('call', 'fib'))
"""
_TAKES_EVERY_NUMBER = """
import sys
def answer():
    fib(10)
    seen, monitoring = [], sys.monitoring
    for number in range(6):
        monitoring.use_tool_id(number, 'mine')
        monitoring.register_callback(
            number, monitoring.events.PY_START, lambda code, offset: seen.append(code.co_name)
        )
        monitoring.set_events(number, monitoring.events.PY_START)
    fib(10)
    for number in range(6):
        monitoring.set_events(number, 0)
    return seen.count('fib') / 6
"""


@pytest.mark.parametrize(
    'answer',
    [
        _PROFILES_A_CALL,
        _PROFILES_FROM_ITS_IMPORT_ON,
        pytest.param(_TAKES_EVERY_NUMBER, marks=_MONITORING),
    ],
    ids=['a-call', 'from-its-import-on', 'monitoring'],
)
def test_an_answer_that_profiles_itself_counts_every_call(local_dg: DeepGym, answer: str) -> None:
    source, gym = _FIB + answer, _gym(_FILES)

    ordinary, qa = (local_dg.run(env, source) for env in (gym, watching(gym)))

    assert float(ordinary.output) == float(qa.output) == 177
    assert _ran(qa, 'a.py', source)
    assert not _ran(ordinary, 'a.py', source)


_CALLS_B = 'import b\ndef answer(): return b.work()\n'
_LOADS_B_LATE = 'def answer():\n    import b\n    return b.work()\n'
_LOADS_B_IN_A_THREAD = """
import threading
def answer():
    thread = threading.Thread(target=__import__, args=('b',))
    thread.start()
    thread.join()
    import b
    return b.work()
"""
_IN_A_THREAD = """
import b, threading
def answer():
    thread = threading.Thread(target=b.work)
    thread.start()
    thread.join()
"""
_GOES_ON = 'def steps():\n    yield\n    yield 7\nwork = steps().send\nwork(None)\n'
_IS_THROWN = """
def steps():
    try:
        yield
    except ValueError:
        yield 7
going = steps()
next(going)
work = going.throw
"""
_PROFILES_B = """
import b, cProfile
def answer():
    with cProfile.Profile():
        return b.work()
"""
_TAKES_OUR_NUMBER = """
import b, sys
def answer():
    sys.monitoring.use_tool_id(5, 'mine')
    got = b.work()
    sys.monitoring.free_tool_id(5)
    return got
"""
_HAD_OUR_NUMBER = """
import b, sys
monitoring, start = sys.monitoring, sys.monitoring.events.PY_START
monitoring.use_tool_id(5, 'mine')
monitoring.register_callback(5, start, lambda code, offset: monitoring.DISABLE)
monitoring.set_events(5, start)
b.work()
monitoring.set_events(5, 0)
monitoring.free_tool_id(5)
def answer(): return b.work()
"""
_WORK = 'def work(): return 7\n'
_FILES_AND_WHETHER_B_RAN = {
    'called': (_CALLS_B, _WORK, True),
    'late': (_LOADS_B_LATE, _WORK, True),
    'late-in-a-thread': (_LOADS_B_IN_A_THREAD, _WORK, True),
    'goes-on': ('import b\ndef answer(): return b.work(None)\n', _GOES_ON, True),
    'thrown': ('import b\ndef answer(): return b.work(ValueError())\n', _IS_THROWN, True),
    'loaded': ('import b\ndef answer(): return b.LIMIT\n', f'{_WORK}LIMIT = 7\n', False),
    'in-a-thread': (_IN_A_THREAD, _WORK, _MONITORS),
    'profiled': (_PROFILES_B, _WORK, True),
    'monitored': pytest.param(_TAKES_OUR_NUMBER, _WORK, True, marks=_MONITORING),
    'monitored-before': pytest.param(_HAD_OUR_NUMBER, _WORK, True, marks=_MONITORING),
}


@pytest.mark.parametrize(
    ('a', 'b', 'ran'), _FILES_AND_WHETHER_B_RAN.values(), ids=list(_FILES_AND_WHETHER_B_RAN)
)
def test_qa_learns_which_files_ran(local_dg: DeepGym, a: str, b: str, ran: bool) -> None:
    result = local_dg.run(watching(_gym(f'B = {b!r}\n{_FILES}')), a)

    assert (_ran(result, 'a.py', a), _ran(result, 'b.py', b)) == (True, ran)


def test_a_patched_file_counts_by_a_call_only_whatever_its_name(local_dg: DeepGym) -> None:
    source = 'def answer(): return 7\nLIMIT = 7\n'
    files = _PATCH.replace('a.py', 'solution.py')  # The name that a plain answer has for QA.

    for asked, ran in (('LIMIT', False), ('answer()', True)):
        env = watching(_gym(f"{files}got = load_files(files, 'solution.py').{asked}"))
        result = local_dg.run(env, _patch(source, 'solution.py'))
        assert (result.output, _ran(result, 'solution.py', source)) == ('7', ran)


def test_it_learns_so_from_a_call_after_one_that_raised(local_dg: DeepGym) -> None:
    answer = """
import b
calls = []
def first(): return 7
def answer():
    calls.append(b.work())
    return 1 // (len(calls) - 1)
"""
    asks = f"""
B = {_WORK!r}
module = {_LOADED}
module.first()
try:
    module.answer()
except ZeroDivisionError:
    got = module.answer()
"""

    result = local_dg.run(watching(_gym(asks)), answer)

    assert result.output == '1' and _ran(result, 'b.py', _WORK)


def test_an_old_python_runs_at_full_speed_once_every_file_was_seen(local_dg: DeepGym) -> None:
    answer = 'import sys\ndef answer(): return sys.getprofile() is None\n'

    result = local_dg.run(watching(_gym(_FILES)), answer)

    assert result.output == 'true' and _ran(result, 'a.py', answer)


@_MONITORING
def test_a_newer_one_looks_at_each_function_once(local_dg: DeepGym) -> None:
    answer = f"""
import b, sys
{_FIB}
looks, monitoring, start = [], sys.monitoring, sys.monitoring.events.PY_START
def own(code, offset):
    looks.append(('own', code.co_name))
    return monitoring.DISABLE
monitoring.use_tool_id(3, 'own')
monitoring.register_callback(3, start, own)
monitoring.set_events(3, start)
def answer():
    ours = monitoring.register_callback(5, start, None)
    monitoring.register_callback(
        5, start, lambda code, at: looks.append(('ours', code.co_name)) or ours(code, at)
    )
    fib(10)
    return sorted(who for who, name in looks if name == 'fib')
"""
    twice = f"B = 'def work(): pass'\nanswer = {_LOADED}.answer\ngot = answer(), answer()"

    result = local_dg.run(watching(_gym(twice)), answer)

    assert json.loads(result.output) == [['ours', 'own']] * 2
