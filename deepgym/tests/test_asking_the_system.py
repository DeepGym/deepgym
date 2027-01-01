"""Some modules start a program in the working folder to learn about the system, and the client of a
model that judges asks them. In a session that is the agent's folder, but nobody reads the work."""

from __future__ import annotations

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment
from deepgym.models import RunResult

_ASKS = {
    'platform': 'import platform; platform.platform()',
    'ctypes.util': "import ctypes.util; ctypes.util.find_library('c')",
    # These start one only on some systems, so a stand-in does it under their names.
    **{
        name: f"exec('import subprocess; subprocess.run([\\'true\\'])', {{'__name__': '{name}'}})"
        for name in ('uuid', 'distro', 'distro.distro')
    },
}
_READS = "open('answer.txt').read()"


def _score(dg: DeepGym, *before: str) -> RunResult:
    """What a session gives if its verifier does *before*, and then the judge's server is down."""
    verifier = '\n'.join([*before, "raise ConnectionError('the judge is down')"])
    env = MultiTurnEnvironment(task='t', final_verifier_code=verifier)
    with dg.session(env) as session:
        session.start()
        session.step(Action(action_type='write_file', path='answer.txt', content='42'))
        return session.score()


@pytest.mark.parametrize('asks', _ASKS.values(), ids=_ASKS)
def test_asking_the_system_is_not_reading_the_work(local_dg: DeepGym, asks: str) -> None:
    result = _score(local_dg, asks)
    assert (result.has_verdict, result.error_type) == (False, 'runtime_error')


@pytest.mark.parametrize(
    'before',
    [
        (_ASKS['platform'], _READS),
        (_READS, _ASKS['platform']),
        ("import platform; platform.architecture('answer.txt')",),
        ("import subprocess; subprocess.run(['true'])",),
    ],
    ids=['then it reads', 'it has read before', 'about a file there', 'any other program'],
)
def test_what_reads_it_still_counts(local_dg: DeepGym, before: tuple[str, ...]) -> None:
    result = _score(local_dg, *before)
    assert (result.score, result.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize(
    'sets',
    [
        "os.environ['PATH'] = '/usr/bin:' + os.getcwd()",
        "os.environ['PATH'] = ''",  # That is the working folder too.
        "os.environ['LD_LIBRARY_PATH'] = os.getcwd()",
        "os.environ['LIBRARY_PATH'] = os.getcwd()",
        "os.environ['LD_PRELOAD'] = os.path.abspath('answer.txt')",
    ],
)
def test_so_does_what_may_start_the_agents_own(local_dg: DeepGym, sets: str) -> None:
    """The verifier has programs or libraries looked for in the agent's folder."""
    result = _score(local_dg, f'import os; {sets}', _ASKS['platform'])
    assert (result.score, result.error_type) == (0.0, 'solution_error')
