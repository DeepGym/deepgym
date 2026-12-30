"""Exported to Harbor, each bundled gym and each that ``deepgym new`` makes pays its own solution
in full and an idle agent nothing."""

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.harbor import export_environment
from deepgym.harbor.export_parts import WORKDIR
from deepgym.judge import SANDBOX_ROOT
from deepgym.models import Environment, VerifierMode
from deepgym.registry import load_environment_dir
from tests.test_envs_smoke import ENVS_DIR
from tests.test_harbor_export import _MARK, run_parser
from tests.test_verdict_line import (
    READS_AND_PRINTS,
    SAYS_IT_PASSED,
    STARTS_A_SEARCH,
    ends_itself,
)

_GYMS = [
    folder.relative_to(ENVS_DIR).as_posix()
    for folder in sorted(task.parent for task in ENVS_DIR.rglob('task.md'))
    if folder.parent.name != 'computer_use'  # a Harbor task has no desktop, so none exports
]


def _reward(task: Path, place: Path, *, solved: bool) -> float:
    """What the exported *task* pays its own solve.sh, or an agent that does nothing. The judge runs
    as tests/judge.sh has it, with that command and those variables, but as this user: two folders
    in *place* stand in for the agent's and the judge's."""
    app, judge = place / 'app', place / 'judge'
    app.mkdir(parents=True)
    if (files := task / 'environment' / 'files').is_dir():
        shutil.copytree(files, app, dirs_exist_ok=True)
    shutil.copytree(task / 'tests' / 'deepgym', judge)
    for made in ('solution', 'tmp'):  # by judge_setup.sh
        (judge / made).mkdir(exist_ok=True)

    def here(text: str) -> str:
        return text.replace(WORKDIR, str(app)).replace(SANDBOX_ROOT, str(judge))

    def bash(script: str, *variables: str, name: str = 'bash') -> subprocess.CompletedProcess[str]:
        path = f'PATH={Path(sys.executable).parent}:/usr/bin:/bin'  # python3: this one
        command = ['/usr/bin/env', '-i', *variables, path, 'bash', '-c', here(script), name]
        return subprocess.run(command, capture_output=True, text=True)

    if solved:
        solve = task / 'solution' / 'solve.sh'
        assert bash(solve.read_text(), name=str(solve)).returncode == 0
    test_sh = (task / 'tests' / 'test.sh').read_text()
    lines = test_sh.splitlines()
    for line in lines:
        if ' cp -P ' in line:  # a single-turn task's answer, without the time limit before it
            bash(f'cp {line.partition(" cp ")[2]}')
    *_, given, command = (task / 'tests' / 'judge.sh').read_text().splitlines()
    not_here = ('export', 'DEEPGYM_ISOLATION=')
    variables = [here(word) for word in shlex.split(given) if not word.startswith(not_here)]
    graded = bash(shlex.split(command)[-1], *variables, f'DEEPGYM_CONSULTED={_MARK}')
    before, _, parser = test_sh.rpartition(" <<'EOF'\n")
    parser, reported = parser.split('\nEOF\n', 1)[0], before[-1]
    code, logs = run_parser(
        parser, place / 'parser', graded.stdout, graded.returncode, reported=reported
    )
    assert code == 0, graded.stdout + graded.stderr
    return json.loads((logs / 'reward.json').read_text())['reward']


@pytest.mark.parametrize('gym', [*_GYMS, *(f'new {kind}' for kind in KINDS)])
def test_an_exported_gym_pays_its_own_solution_and_no_idle_agent(tmp_path: Path, gym: str) -> None:
    made = scaffold('made', gym.removeprefix('new '), tmp_path) if gym.startswith('new ') else None
    task = export_environment(load_environment_dir(made or ENVS_DIR / gym), tmp_path / 'tasks')

    assert _reward(task, tmp_path / 'solved', solved=True) == 1.0
    assert _reward(task, tmp_path / 'idle', solved=False) == 0.0


_WRONG, _NO_VERDICT = '{"score": 0.0, "passed": false}', '{"status": "failed"}'


@pytest.mark.parametrize(
    ('mode', 'code', 'reward'),
    [
        *(
            pytest.param(mode, ends_itself(last, how), 0.0, id=f'{mode}-{how}')
            for mode in ('script', 'body', 'verify_function')
            for last, how in ((_WRONG, 'another-program'), (_NO_VERDICT, 'os._exit'))
        ),
        pytest.param('auto', READS_AND_PRINTS, 0.0, id='what-verify-returns'),
        pytest.param('auto', STARTS_A_SEARCH.replace('WHAT', '0.5'), 0.5, id='with-a-server'),
    ],
)
def test_an_exported_task_pays_by_the_verifiers_own_word(
    tmp_path: Path, mode: VerifierMode, code: str, reward: float
) -> None:
    env = Environment(name='made', task='t', verifier_code=code, verifier_mode=mode)
    task = export_environment(env, tmp_path / 'tasks')
    (files := task / 'environment' / 'files').mkdir()
    (files / 'solution.py').write_text(SAYS_IT_PASSED)

    assert _reward(task, tmp_path / 'run', solved=False) == reward


@pytest.mark.parametrize('end', ['', '\n', '\n\n\n', '\n \n \n'])
def test_solve_sh_writes_the_reference_as_it_is(tmp_path: Path, end: str) -> None:
    """Blank lines at the end of a diff can be lines of its last hunk. Only a newline that is not
    there comes on top."""
    gym = scaffold('made', 'repo-patch', tmp_path)
    reference = gym / 'reference_solution.diff'
    reference.write_text(reference.read_text().rstrip() + end)
    task = export_environment(load_environment_dir(gym), tmp_path / 'tasks')

    assert _reward(task, tmp_path / 'solved', solved=True) == 1.0
    written = (tmp_path / 'solved' / 'app' / 'solution.diff').read_bytes()
    assert written == reference.read_bytes() + (b'' if end else b'\n')
