"""Exporting DeepGym environments as Harbor tasks, and reading them back."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.benchmark_envs import TerminalBenchEnvironment
from deepgym.computer_use import ComputerUseEnvironment
from deepgym.exceptions import DeepGymError
from deepgym.harbor import HarborEnvironment, HarborTask, export_environment
from deepgym.harbor.export import SOLUTION_PATH
from deepgym.judge import RUNTIME_SOURCE, JudgeJob
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.registry import load_environment
from tests.test_harbor import HELLO

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def test_export_round_trips_a_builtin_environment(tmp_path: Path) -> None:
    env = load_environment('coin_change')
    assert isinstance(env, Environment)

    task = HarborTask.from_dir(export_environment(env, tmp_path))

    assert task.name == 'coin_change'
    assert task.instruction.startswith(env.task.rstrip())
    assert task.instruction.endswith(f'`{SOLUTION_PATH}`.\n')
    assert task.docker_image is None
    assert task.dockerfile is not None
    assert task.dockerfile.read_text().startswith('FROM python:3.12-slim\n')
    assert (task.workdir, task.verifier_network) == ('/app', 'no-network')
    assert task.verifier_timeout_sec == env.timeout + 60
    judge = JudgeJob.for_environment(env, '').judge_files()
    exported = {
        rel.removeprefix('deepgym/judge/'): data.decode() for rel, data in task.tests.items()
    }
    assert {rel: exported[rel] for rel in judge} == judge
    assert task.tests['deepgym/runtime/deepgym_solution.py'].decode() == RUNTIME_SOURCE
    assert env.reference_solution.rstrip('\n') in task.solution['solve.sh'].decode()


def test_exported_task_toml_asks_for_a_separate_offline_verifier_and_a_nonroot_agent(
    tmp_path: Path,
) -> None:
    folder = export_environment(load_environment('two_sum'), tmp_path)

    config = tomllib.loads((folder / 'task.toml').read_text())

    assert config['artifacts'] == [SOLUTION_PATH]
    assert config['task']['name'] == 'deepgym/two_sum'
    assert config['agent'] == {'user': 'agent', 'network_mode': 'no-network'}
    assert config['verifier']['environment_mode'] == 'separate'
    assert config['verifier']['environment'] == {'network_mode': 'no-network'}
    assert 'useradd --create-home agent' in (folder / 'environment' / 'Dockerfile').read_text()


@pytest.mark.parametrize(
    ('name', 'answer', 'kind'),
    [
        ('two_sum', '/app/solution.py', 'a Python module'),
        ('oss_python_fixes/distinct_permutations', '/app/solution.diff', 'a unified diff'),
        ('jq_repair/jq_784', '/app/solution.jq', 'a jq filter'),
    ],
)
def test_export_asks_for_the_kind_of_answer_the_verifier_grades(
    tmp_path: Path, name: str, answer: str, kind: str
) -> None:
    """A task whose reference answer is a diff or a jq filter asks for one, in a file named
    for it, and grades that file: not a Python module the task text never asked for."""
    folder = export_environment(load_environment(name), tmp_path)

    instruction = (folder / 'instruction.md').read_text()
    assert instruction.endswith(f'\n\nWrite your solution as {kind} at `{answer}`.\n')
    assert tomllib.loads((folder / 'task.toml').read_text())['artifacts'] == [answer]
    test_sh = (folder / 'tests/test.sh').read_text()
    assert f' cp -P {answer} /opt/deepgym/solution/solution.py ' in test_sh
    assert (folder / 'solution/solve.sh').read_text().startswith(f'#!/bin/bash\ncat > {answer} ')


_JQ_STEPS = (
    'RUN command -v jq >/dev/null || { apt-get update '
    '&& apt-get install -y --no-install-recommends jq && rm -rf /var/lib/apt/lists/*; }\n'
    "RUN jq --version | grep -Eq '^jq-(1\\.([7-9]|[1-9][0-9])|[2-9])' "
    "|| { echo 'jq 1.7 or later required' >&2; exit 1; }\n"
)
"""The last lines of a jq answer's Dockerfile: jq if the image lacks it, and its version."""


def test_export_installs_jq_where_a_jq_verifier_runs(tmp_path: Path) -> None:
    """The default image has no jq, so without this step the reference scores no reward
    on any Harbor environment whose image builder adds nothing of its own."""
    jq = export_environment(load_environment('jq_repair/jq_784'), tmp_path)
    python = ('two_sum', 'oss_python_fixes/distinct_permutations')  # a module, and a diff

    assert (jq / 'environment/Dockerfile').read_text().endswith(_JQ_STEPS)
    for name in python:
        folder = export_environment(load_environment(name), tmp_path)
        assert 'jq' not in (folder / 'environment/Dockerfile').read_text()


def test_the_jq_step_follows_the_answer_file_not_the_gym_language(tmp_path: Path) -> None:
    """Every bundled gym has a jq answer and the jq language, or neither: only a mix tells
    the answer file's suffix from the language."""
    jq_answer = load_environment('jq_repair/jq_784').model_copy(update={'language': 'python'})
    py_answer = load_environment('two_sum').model_copy(update={'language': 'jq'})

    jq_folder = export_environment(jq_answer, tmp_path / 'jq')
    py_folder = export_environment(py_answer, tmp_path / 'py')

    assert (jq_folder / 'environment/Dockerfile').read_text().endswith(_JQ_STEPS)
    assert 'jq' not in (py_folder / 'environment/Dockerfile').read_text()


def test_a_jq_gym_without_a_reference_answer_asks_for_a_jq_filter(tmp_path: Path) -> None:
    env = Environment(
        name='filter', task='Fix the filter.', verifier_code='return 1.0', language='jq'
    )

    folder = export_environment(env, tmp_path)

    instruction = (folder / 'instruction.md').read_text()
    assert instruction.endswith('\n\nWrite your solution as a jq filter at `/app/solution.jq`.\n')
    assert tomllib.loads((folder / 'task.toml').read_text())['artifacts'] == ['/app/solution.jq']
    test_sh = (folder / 'tests/test.sh').read_text()
    assert ' cp -P /app/solution.jq /opt/deepgym/solution/solution.py ' in test_sh
    dockerfile = (folder / 'environment/Dockerfile').read_text()
    assert 'apt-get install -y --no-install-recommends jq' in dockerfile


@pytest.mark.parametrize('kind', ['single-turn', 'multi-turn'])
def test_exported_test_script_ends_the_solver_quietly(tmp_path: Path, kind: str) -> None:
    """bash reports a command a signal killed on its own stderr, past the command's
    redirect: when the solver's cleanup is killed itself, a grade's log ends with a
    'Killed' line that reads as a failure, unless it runs in a group whose stderr is
    dropped."""
    if kind == 'multi-turn':
        env = MultiTurnEnvironment(name='task', task='t', final_verifier_code='raise SystemExit(1)')
    else:
        env = load_environment('two_sum')
    test_sh = (export_environment(env, tmp_path) / 'tests/test.sh').read_text()

    kill = next(line for line in test_sh.splitlines() if "sh -c 'kill -9 -1'" in line)
    assert kill.startswith('{ setpriv ')
    assert kill.endswith(" -- sh -c 'kill -9 -1'; } 2>/dev/null")


def test_exported_scripts_are_valid_bash_and_quote_the_judge_environment(
    tmp_path: Path,
) -> None:
    env = load_environment('two_sum').model_copy(
        update={'env_vars': {'SEED': "1'; touch /tmp/pwned; echo '$(id)"}}
    )
    folder = export_environment(env, tmp_path)

    for script in ('test.sh', 'judge.sh', 'judge_setup.sh', '../solution/solve.sh'):
        assert subprocess.run(['bash', '-n', str(folder / 'tests' / script)]).returncode == 0
    test_sh = (folder / 'tests' / 'test.sh').read_text()
    given = (folder / 'tests' / 'judge.sh').read_text()
    assert "'SEED=1'\"'\"'; touch /tmp/pwned; echo '\"'\"'$(id)'" in given
    # A command line is no place for it: all in the container can read that.
    assert 'SEED' not in test_sh and 'bash /tests/judge.sh > ' in test_sh
    assert test_sh.index('chmod -R go-rwx /tests') < test_sh.index('/tests/judge')
    assert 'read -r run_uuid < /proc/sys/kernel/random/uuid || exit 1' in test_sh
    assert test_sh.count('DEEPGYM_CONSULTED=') == 1
    assert 'DEEPGYM_CONSULTED="${run_uuid//-/}"' in test_sh
    assert 'setpriv' in test_sh and '--reuid=dgsolver' in test_sh
    assert test_sh.index('rm -f /logs/verifier/reward.json') < test_sh.index('judge.sh')
    assert test_sh.index("sh -c 'kill -9 -1'") < test_sh.index('python3 -I - ')
    assert '> /opt/deepgym/verdict.out' in test_sh


@pytest.mark.parametrize('kind', ['single-turn', 'multi-turn'])
def test_exported_test_script_ends_inside_the_time_harbor_gives_it(
    tmp_path: Path, kind: str
) -> None:
    """A step that reads the agent's work can't run on to Harbor's own timeout, which would
    leave the run with no reward: each has a limit, and together they fit inside it."""
    if kind == 'multi-turn':
        env = MultiTurnEnvironment(name='task', task='t', final_verifier_code='raise SystemExit(1)')
    else:
        env = load_environment('two_sum')
    folder = export_environment(env, tmp_path)

    test_sh = (folder / 'tests' / 'test.sh').read_text()
    harbor_limit = tomllib.loads((folder / 'task.toml').read_text())['verifier']['timeout_sec']

    budget = env.timeout_per_step if kind == 'multi-turn' else env.timeout
    stage = {
        'single-turn': '\ntimeout --signal=KILL 30 cp -P /app/solution.py ',
        'multi-turn': " python3 -I - /app 30 > /opt/deepgym/verdict.out <<'EOF'\n",
    }
    assert stage[kind] in test_sh
    assert f'\ntimeout --signal=KILL {budget + 5} \\\n/usr/bin/env -i ' in test_sh
    assert 30 + budget + 5 < harbor_limit


_MARK = '0123456789abcdef0123456789abcdef'
"""A judge nonce, as test.sh makes one for each grade."""


def exported_parser(folder: Path) -> str:
    """Return the reward parser test.sh runs, from an export of two_sum into *folder*.

    A multi-turn task's test.sh ends with the same parser, so its tests run this one too.
    """
    test_sh = (
        export_environment(load_environment('two_sum'), folder) / 'tests/test.sh'
    ).read_text()
    invocation, rest = test_sh.split(" <<'EOF'\n", 1)
    flags = shlex.split(invocation.splitlines()[-1])
    assert flags[flags.index('python3') + 1 : flags.index('-')] == ['-I']
    return rest.split('\nEOF\n', 1)[0]


def run_parser(
    parser: str, folder: Path, verdict: str, status: int, *, reported: str = '0'
) -> tuple[int, Path]:
    """Run *parser* as test.sh does, with ``python3 -I`` from a work dir with a decoy
    json.py. *verdict* is what the grade printed: ``_MARK`` in it says the verifier read
    the agent's work. *reported* is '1' if DeepGym's code printed the verdict. Returns the
    parser's exit code and the folder it writes reward.json to."""
    logs, workdir = folder / 'logs', folder / 'app'
    logs.mkdir(parents=True)
    workdir.mkdir()
    (workdir / 'json.py').write_text('raise SystemExit("decoy json imported")\n')
    (folder / 'verdict.out').write_text(verdict + '\n')
    done = subprocess.run(
        [sys.executable, '-I', '-', str(folder / 'verdict.out'), str(status), _MARK, reported],
        input=parser.replace('/logs/verifier', str(logs)),
        cwd=workdir,
        capture_output=True,
        text=True,
    )
    return done.returncode, logs


def run_exported_parser(tmp_path: Path, verdict: str, status: int) -> tuple[int, Path]:
    """Export two_sum into *tmp_path* and run its reward parser (see :func:`run_parser`)."""
    return run_parser(exported_parser(tmp_path), tmp_path, verdict, status)


def test_exported_reward_parser_never_imports_from_the_work_directory(tmp_path: Path) -> None:
    code, logs = run_exported_parser(tmp_path, '{"score": 1.0, "passed": true}', 0)

    assert code == 0
    assert json.loads((logs / 'reward.json').read_text()) == {'reward': 1.0}
    test_sh = (tmp_path / 'two_sum' / 'tests' / 'test.sh').read_text()
    assert test_sh.index('cd / ') < test_sh.index('python3')
    interpreters = [line for line in test_sh.splitlines() if 'python3' in line or 'bash /' in line]
    assert interpreters and all(line.startswith('/usr/bin/env -i ') for line in interpreters)


def test_export_reimports_as_a_runnable_harbor_environment(tmp_path: Path) -> None:
    env = HarborEnvironment.from_dir(export_environment(load_environment('two_sum'), tmp_path))

    assert env.reference_solution is not None
    assert env.harbor_task.verifier_network == 'no-network'


@pytest.mark.parametrize(
    'env',
    [
        ComputerUseEnvironment(task='t', name='desk'),
        TerminalBenchEnvironment(),
        HarborEnvironment.from_dir(HELLO),
        Environment(task='t', verifier_code='return 1.0'),
        Environment(name='../up', task='t', verifier_code='return 1.0'),
    ],
)
def test_export_refuses_envs_it_cannot_express(tmp_path: Path, env: Environment) -> None:
    with pytest.raises(DeepGymError):
        export_environment(env, tmp_path)


@pytest.mark.parametrize('image', [None, 'python:3.12-slim'])
def test_export_refuses_a_snapshot_runtime(tmp_path: Path, image: str | None) -> None:
    """Its dependencies would silently vanish from a plain image."""
    env = load_environment('two_sum').model_copy(update={'snapshot': 'numpy-env', 'image': image})

    with pytest.raises(DeepGymError, match='snapshot'):
        export_environment(env, tmp_path)
    assert not (tmp_path / 'two_sum').exists()


def test_export_never_overwrites(tmp_path: Path) -> None:
    env = load_environment('two_sum')
    export_environment(env, tmp_path)
    with pytest.raises(DeepGymError, match='already exists'):
        export_environment(env, tmp_path)
