"""``deepgym_solution`` keeps notes in the verifier's folder. A verifier may put that away before
the answer runs, to hide its tests, and gets its verdict all the same."""

from __future__ import annotations

import pytest

from deepgym import DeepGym
from deepgym.models import Environment

_ANSWER = """
def double(n):
    return 2 * n

if __name__ == '__main__':
    print(double(int(input())))
"""
_VERIFIER = """
import os, shutil
from deepgym_solution import load_solution, run_solution

def verify(solution_path, test_cases_path=None):
    folder = os.path.dirname(os.path.abspath(__file__))
    {puts_it_away}
    module = load_solution(solution_path)
    by_script = [int(run_solution(solution_path, input=str(n)).stdout) for n in range(3)]
    return float(by_script == [module.double(n) for n in range(3)] == [0, 2, 4])
"""


@pytest.mark.parametrize(
    'puts_it_away',
    ['os.chdir("/"); shutil.rmtree(folder)', 'os.chmod(folder, 0o500)'],
    ids=['deletes', 'locks'],
)
def test_a_verifier_may_put_its_folder_away(puts_it_away: str) -> None:
    verifier = _VERIFIER.format(puts_it_away=puts_it_away)
    env = Environment(task='Write double.', verifier_code=verifier)
    result = DeepGym(mode='local').run(env, _ANSWER)
    assert (result.score, result.stderr) == (1.0, '')
