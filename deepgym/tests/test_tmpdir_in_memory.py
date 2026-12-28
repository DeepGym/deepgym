"""TMPDIR in /dev/shm, where some people keep it so that small files stay in memory. The local
sandbox on Linux has a /dev of its own, which must not cover what a run has in there."""

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym import DeepGym, judge, local_reads
from deepgym.factory.scaffold import scaffold
from deepgym.models import Action, Environment, MultiTurnEnvironment
from deepgym.registry import load_environment_dir
from tests.test_local_reads import read_by

pytestmark = pytest.mark.skipif(
    judge.local_isolation_kind() != 'bwrap', reason='only a sandbox on Linux has /dev/shm'
)

_CHECK = """
import json, sys
from deepgym_solution import load_solution, run_solution

answer = (sys.argv[1:] or ['answer.py'])[0]
print(json.dumps({'score': float(RIGHT), 'passed': True, 'details': run_solution(answer).stdout}))
"""
_ANSWER = """
import glob, os

def f():
    return 42

if __name__ == '__main__':
    print(*[os.path.basename(path) for path in glob.glob('/dev/shm/**/*.*', recursive=True)])
"""


@pytest.fixture(autouse=True)
def in_memory(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The folder for temporary files, for a process that has started no run yet."""
    with tempfile.TemporaryDirectory(dir='/dev/shm') as folder:
        monkeypatch.setattr(tempfile, 'tempdir', folder)
        monkeypatch.setattr(judge, '_runs_root', [])
        yield Path(folder)


@pytest.mark.parametrize(
    'right', ['load_solution(answer).f() == 42', 'run_solution(answer).returncode == 0']
)
def test_a_right_answer_is_right_and_sees_nothing_else_there(
    in_memory: Path, local_dg: DeepGym, right: str
) -> None:
    """As in any other folder, with one answer and in a session."""
    (in_memory / 'beside.txt').write_text('of somebody else')
    check = _CHECK.replace('RIGHT', right)

    single = Environment(task='t', verifier_code=check, verifier_mode='script')
    one = local_dg.run(single, _ANSWER)
    with local_dg.session(MultiTurnEnvironment(task='t', final_verifier_code=check)) as session:
        session.start()
        session.step(Action(action_type='write_file', path='answer.py', content=_ANSWER))
        several = session.score()

    assert (one.score, several.score) == (1, 1), one.output + several.output
    for run, own in ((one, 'solution.py'), (several, 'answer.py')):
        seen = run.output.split()
        assert own in seen and not {'verifier.py', 'beside.txt'} & {*seen}


def test_packages_there_are_shown_but_never_the_files_of_the_environment(
    in_memory: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As when Python itself is there."""
    packages, real = in_memory / 'site-packages', local_reads.python_trees
    monkeypatch.setattr(judge, 'python_trees', lambda shown: [*real(shown), str(packages)])
    gym, beside = scaffold('gym', 'function', packages / 'gyms'), packages / 'beside.py'
    beside.write_text('here = True\n')

    read = read_by(load_environment_dir(gym), [gym / 'verifier.py', beside], local_dg)

    assert read == ['beside.py']
