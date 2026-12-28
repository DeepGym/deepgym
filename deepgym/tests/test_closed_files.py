"""A verifier may close its stdin, stdout or stderr. What it still prints goes nowhere then, and
what it learns of the answer stays right."""

from __future__ import annotations

import pytest

from deepgym import DeepGym
from deepgym.models import Environment
from deepgym.qa.patch_reference import witnessing

_ANSWER = """
import sys

def double(n):
    while n < 0:
        pass
    return 2 * n

if __name__ == '__main__':
    print('of the answer', file=sys.stderr)
    print(double(int(input())))
"""
_VERIFIER = """
import json, os, sys
from deepgym_solution import SolutionTimeoutError, load_solution, run_solution

def prints():
    for number in (1, 2):
        try:
            os.write(number, b'of the verifier\\n')
        except OSError:
            pass

def call(n):
    module = load_solution(path)
    prints()
    return module.double(n) == 2 * n

def script(n):
    done = run_solution(path, input=str(n))
    prints()
    return (done.stdout, done.stderr) == (f'{{2 * n}}\\n', 'of the answer\\n')

def is_cut_off(case):
    try:
        case()
    except SolutionTimeoutError:
        return True
    return False

path, verdict, right = sys.argv[1], os.dup(1), []
for steps in [(call, script), (script, call)]:
    {closes}  # before the first start, and between two
    right += [step(n) for n, step in enumerate(steps)]
    right.append(is_cut_off(lambda: run_solution(path, input='-1', timeout=1)))
module = load_solution(path)
{closes}  # and after the last one
right += [module.double(3) == 6, is_cut_off(lambda: module.double(-1))]
share = sum(right) / len(right)
said = {{'score': share, 'passed': share == 1, 'details': str(right)}}
os.write(verdict, json.dumps(said).encode())
"""


@pytest.mark.parametrize('closes', ['os.close(2)', 'os.closerange(0, 3)', 'sys.stderr.close()'])
def test_a_verifier_may_close_its_standard_files(closes: str) -> None:
    code = _VERIFIER.format(closes=closes)
    env = Environment(
        task='Write double.', verifier_code=code, verifier_mode='script', case_timeout=1
    )
    # As `deepgym qa` runs it, so that each call is noted on stderr too.
    result = DeepGym(mode='local').run(witnessing(env), _ANSWER)
    assert (result.score, result.has_verdict) == (1.0, True), result.output


_FOR_PATCHES = """
import os, sys
from deepgym_solution import apply_patch, load_files, solution_source

def verify(solution_path, test_cases_path=None):
    sys.stderr.close()
    files = {'m.py': 'def double(n):\\n    return n\\n'}
    module = load_files(apply_patch(solution_source(solution_path), files), 'm.py')
    os.close(2)
    return float(module.double(2) == 4)
"""
_PATCH = """--- a/m.py
+++ b/m.py
@@ -1 +1 @@
 def double(n):
-    return n
+    return 2 * n
"""


def test_a_right_patch_passes_with_a_closed_stderr() -> None:
    # The judge says there that the header counts one line too few, and which files a call used.
    env = Environment(task='Fix double.', verifier_code=_FOR_PATCHES)
    assert DeepGym(mode='local').run(env, _PATCH).score == 1.0
