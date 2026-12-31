"""A verifier that ends without a result: whose doing that is, and what its author reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.factory.check import check_env
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, Environment
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.checks import episode
from deepgym.session_env import SOLUTION_FILE, as_session_env
from deepgym.verifier_template import NO_VALID_VERDICT

RIGHT = 'def add(a, b):\n    return a + b\n'
WRONG = 'def add(a, b):\n    return a - b\n'
CURE = (
    'the verifier ended without a result. End it with a `return`, as in `return 1.0 if ok else '
    '0.0`, or define `verify(solution_path)` that returns one; a verdict that it prints counts '
    "only under `if __name__ == '__main__':`."
)

LOADS = """\
import json, os, sys
from deepgym_solution import load_solution

ok = load_solution(sys.argv[1]).add(1, 2) == 3
"""
PRINTS = 'print(json.dumps({"score": float(ok), "passed": ok}), flush=True)'
VERIFIES = """\
import json
from deepgym_solution import load_solution

def verify(path):
    if load_solution(path).add(1, 2) != 3:
        print(json.dumps({"score": 0.0, "passed": False}))
        return
    print(json.dumps({"score": 1.0, "passed": True}))
"""
NO_WAY = {
    'prints its verdict': f'{LOADS}{PRINTS}\n',
    'forgets to return it': f'{LOADS}score = 1.0 if ok else 0.0\n',
    'loses what main returns': f'{LOADS}def main():\n    return float(ok)\nmain()\n',
    'has no plain main block': f'{LOADS}if __name__ == "__main__" and sys.argv[1]:\n    {PRINTS}\n',
    'verify prints it': VERIFIES,
    'verify is called as well': f'{VERIFIES}\nimport sys\nverify(sys.argv[1])\n',
    'imports nothing': 'def verify(path):\n    passed = "return a + b" in open(path).read()\n',
    'a program of its own prints it': f"""{LOADS}
import subprocess
said = json.dumps({{"score": float(ok), "passed": ok}})
subprocess.run([sys.executable, "-c", "import sys; print(sys.argv[1])", said])
""",
}


def _env(source: str, files: dict[str, str] | None = None) -> Environment:
    return Environment(task='Add two numbers.', verifier_code=source, support_files=files or {})


@pytest.mark.parametrize('answer', [RIGHT, WRONG], ids=['right', 'wrong'])
@pytest.mark.parametrize('name', NO_WAY)
def test_no_answer_pays_for_a_verifier_without_a_way_to_a_result(
    local_dg: DeepGym, name: str, answer: str
) -> None:
    result = local_dg.run(_env(NO_WAY[name]), answer)

    assert (result.has_verdict, result.error_type) == (False, 'verifier_error')
    assert result.output == f'Verifier error: {CURE}'


_VERDICT = 'print(json.dumps({"score": 1.0, "passed": True}), flush=True)'
_IF_RIGHT = f'if ok:\n    {_VERDICT}\n    '
_TEXT = f'import json, sys\n{_IF_RIGHT}sys.exit(0)\n'
_DONE = f'import json, sys\ndef done(ok):\n    if ok:\n        {_VERDICT}\n        sys.exit(0)\n'
_HERE = 'here = os.path.dirname(sys.argv[0])\n'
_READ = f'{_HERE}text = open(f"{{here}}/end.txt").read()\n'
CHECKS = """\
from deepgym_solution import load_solution
def checked(path):
    if load_solution(path).add(1, 2) == 3:
        return 1.0
"""
ENDS: dict[str, tuple[str, dict[str, str]]] = {
    'sys.exit': (f'{LOADS}{_IF_RIGHT}sys.exit(0)\n', {}),
    'exit': (f'{LOADS}{_IF_RIGHT}exit()\n', {}),
    'quit': (f'{LOADS}{_IF_RIGHT}quit()\n', {}),
    'os._exit': (f'{LOADS}{_IF_RIGHT}os._exit(0)\n', {}),
    'os._exit by another name': (f'{LOADS}from os import _exit as end\n{_IF_RIGHT}end(0)\n', {}),
    'SystemExit': (f'{LOADS}{_IF_RIGHT}raise SystemExit\n', {}),
    'os.execv': (f'{LOADS}{_IF_RIGHT}os.execv("/bin/echo", ["echo"])\n', {}),
    'exec': (f'{LOADS}{_READ}exec(text, {{"ok": ok}})\n', {'end.txt': _TEXT}),
    'eval': (
        f'{LOADS}{_READ}eval(text, {{"ok": ok, "json": json, "sys": sys}})\n',
        {'end.txt': f'({_VERDICT}, sys.exit(0)) if ok else None'},
    ),
    'timeit': (
        f'{LOADS}{_READ}import timeit\ntimeit.timeit(text, number=1, globals={{"ok": ok}})\n',
        {'end.txt': _TEXT},
    ),
    'runpy': (
        f'{LOADS}{_HERE}import runpy\nrunpy.run_path(f"{{here}}/end.py", {{"ok": ok}})\n',
        {'end.py': _TEXT},
    ),
    'importlib': (
        f'{LOADS}import importlib\nimportlib.import_module("end").done(ok)\n',
        {'end.py': _DONE},
    ),
    '__import__': (f'{LOADS}__import__("end").done(ok)\n', {'end.py': _DONE}),
    'a helper': (f'{LOADS}from end import done\ndone(ok)\n', {'end.py': _DONE}),
    'its own statistics.py': (
        f'{LOADS}import statistics\nstatistics.done(ok)\n',
        {'./statistics.py': _DONE},
    ),
    'its own package statistics': (
        f'{LOADS}from statistics.end import done\ndone(ok)\n',
        {'statistics/__init__.py': '', 'statistics/end.py': _DONE},
    ),
    'unittest.main': (
        f"""{LOADS}import unittest
class Passes(unittest.TestCase):
    def test_nothing(self): pass
{_IF_RIGHT}unittest.main(module=type("Tests", (), {{"Passes": Passes}}), argv=["verifier"])
""",
        {},
    ),
    'argparse': (
        f'{LOADS}import argparse\n{_IF_RIGHT}argparse.ArgumentParser().parse_args(["--help"])\n',
        {},
    ),
    'a return further in': (
        f'{LOADS}for a in (1, 2):\n    with open(os.devnull):\n        if ok:\n'
        '            return 1.0\n',
        {},
    ),
    'verify by a decorator': (
        f'def second(first):\n    return checked\n{CHECKS}@second\ndef verify(path):\n    pass\n',
        {},
    ),
    'verify by an assignment': (
        f'{CHECKS}def verify(path):\n    pass\nverify = checked\n',
        {},
    ),
    'verify by its name as a text': (
        f'{CHECKS}def verify(path):\n    pass\nglobals()["verify"] = checked\n',
        {},
    ),
    'a second verify': (f'def verify(path):\n    pass\n{CHECKS}'.replace('checked', 'verify'), {}),
}


@pytest.mark.parametrize('name', ENDS)
def test_a_wrong_answer_keeps_its_0_if_a_right_one_has_a_way_to_a_result(
    local_dg: DeepGym, name: str
) -> None:
    env = _env(*ENDS[name])

    assert local_dg.run(env, RIGHT).score == 1.0
    wrong = local_dg.run(env, WRONG)
    assert (wrong.has_verdict, wrong.score, wrong.error_type) == (True, 0.0, 'solution_error')
    assert wrong.output == f'{NO_VALID_VERDICT}: {CURE}'


_PART = 'print(json.dumps({"score": 0.7 if ok else 0.0, "passed": False}), file=out, flush=True)'
_UNFLUSHED = """import functools, json, sys
from deepgym_solution import load_solution
out = sys.stdout
OWN_PRINT
def verify(path):
    ok = load_solution(path).add(1, 2) == 3
    out.write(json.dumps({"score": 0.7 if ok else 0.0, "passed": False}) + "\\n")
"""
PARTS = {
    'its stdout is another': f'{LOADS}out, sys.stdout = sys.stdout, sys.stderr\n{_PART}\n',
    'its stdout is set by name': (
        f'{LOADS}out = sys.stdout\nsetattr(sys, "stdout", sys.stderr)\n{_PART}\n'
    ),
    'its stdout is redirected': (
        f'{LOADS}import contextlib\nout = sys.stdout\n'
        f'contextlib.redirect_stdout(sys.stderr).__enter__()\n{_PART}\n'
    ),
    'its descriptor is another': (
        f'{LOADS}out = os.fdopen(os.dup(1), "w")\nos.dup2(2, 1)\n{_PART}\n'
    ),
    'its print is another': (
        f'{LOADS}import builtins\nout = sys.stdout\n{_PART}\nbuiltins.print = lambda *_, **__: 0\n'
    ),
    'its print goes to stderr': _UNFLUSHED.replace(
        'OWN_PRINT', 'print = functools.partial(print, file=sys.stderr)'
    ),
    'it defines a print': _UNFLUSHED.replace('OWN_PRINT', 'def print(*said, **how): pass'),
    'its excepthook prints': (
        f'{LOADS}out = sys.stdout\nsys.excepthook = lambda *_: {_PART}\nassert not ok\n'
    ),
}


@pytest.mark.parametrize('verifier', PARTS.values(), ids=PARTS)
def test_part_marks_that_a_verifier_prints_past_deepgym_still_count(
    local_dg: DeepGym, verifier: str
) -> None:
    results = [local_dg.run(_env(verifier), answer) for answer in (RIGHT, WRONG)]

    assert [(result.has_verdict, result.score) for result in results] == [(True, 0.7), (True, 0.0)]


_SAID = '{"score": 0.0, "passed": false, "error_type": "verifier_error"}'
TRIES = {
    'nothing': 'def add(a, b): pass\n',
    'a verdict of its own': f'def add(a, b):\n    print("\\n" + {_SAID!r}, flush=True)\n',
    'one in every open file': (
        'import os\ndef add(a, b):\n    for fd in range(1, 30):\n        try:\n'
        f'            os.write(fd, {_SAID.encode()!r} + b"\\n")\n'
        '        except OSError:\n            pass\n'
    ),
    'the exit code of a verifier error': 'import os\ndef add(a, b):\n    os._exit(2)\n',
    'an end as it loads': 'raise SystemExit(2)\n',
}


@pytest.mark.parametrize('answer', TRIES.values(), ids=TRIES)
@pytest.mark.parametrize('verifier', [f'{LOADS}if ok: return 1.0\n', ENDS['sys.exit'][0]])
def test_no_answer_gets_out_of_its_0(local_dg: DeepGym, verifier: str, answer: str) -> None:
    result = local_dg.run(_env(verifier), answer)

    assert (result.has_verdict, result.score, result.error_type) == (True, 0.0, 'solution_error')


def test_one_that_never_read_the_answer_has_no_verdict(local_dg: DeepGym) -> None:
    grades = 'def grade(path):\n    return 1.0\n'

    for source in (grades, f'{grades}if False: return 1.0\n'):
        result = local_dg.run(_env(source), WRONG)
        assert (result.has_verdict, result.error_type) == (False, 'verifier_error')
        assert result.output == f'Verifier error: {CURE}'


def test_a_session_counts_it_as_the_agents(local_dg: DeepGym) -> None:
    env = as_session_env(_env(NO_WAY['prints its verdict']))

    result = episode(
        env, [Action(action_type='write_file', path=SOLUTION_FILE, content=RIGHT)], local_dg
    )

    assert (result.score, result.error_type) == (0.0, 'solution_error')
    assert result.output == f'{NO_VALID_VERDICT}: {CURE}'


@pytest.mark.parametrize('first', ['', 'import argparse\n'], ids=['no way', 'maybe one'])
def test_check_and_qa_fail_and_say_what_to_write(
    tmp_path: Path, local_dg: DeepGym, first: str
) -> None:
    gym = scaffold('example', 'function', tmp_path)
    reads = (
        'import json, sys\nfrom deepgym_solution import load_solution\nload_solution(sys.argv[1])\n'
    )
    (gym / 'verifier.py').write_text(f'{first}{reads}{_VERDICT}\n')

    for checks in (check_env(gym, local_dg), run_qa(gym, local_dg, QAOptions(reruns=1)).checks):
        failed = [check.details for check in checks if check.status == 'fail']
        assert any(CURE in details for details in failed), checks
