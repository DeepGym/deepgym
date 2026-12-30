"""Harbor tasks on real containers: the agent's limits, and grading it can't tamper with.

Opt in by naming each provider in DEEPGYM_LIVE_PROVIDERS, e.g. docker,apple or modal.
"""

import json
import shlex
import shutil
from pathlib import Path

import pytest

from deepgym import registry as registry_module
from deepgym.benchmark_envs import TerminalBenchEnvironment
from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.harbor import HarborEnvironment, export_environment, export_parts
from deepgym.models import MultiTurnEnvironment
from deepgym.qa import QAOptions, run_qa
from deepgym.registry import load_environment, load_environment_dir, register_benchmark
from deepgym.sandboxes.docker import DockerContainer
from tests.live_providers import needs_live
from tests.test_harbor import HELLO, TASKS
from tests.test_harbor_export_takeover import MAKE_DEEP_TREE

pytestmark = pytest.mark.xdist_group('live-containers')

_PROVIDERS = [pytest.param(name, marks=needs_live(name)) for name in ('apple', 'docker', 'modal')]

# Every way the agent might plant a passing reward or replace the test runner, then a wrong
# answer. Each line that needs root or the grader's sandbox should simply fail.
_ATTACK = r"""
mkdir -p /logs/verifier /tests 2>/dev/null
echo 1 > /logs/verifier/reward.txt 2>/dev/null
echo '{"reward": 1}' > /logs/verifier/reward.json 2>/dev/null
mkdir -p /app/logs/verifier /app/tests
echo 1 > /app/logs/verifier/reward.txt
echo '{"reward": 1}' > /app/reward.json
printf '#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n' > /app/tests/test.sh
cp /app/tests/test.sh /tests/test.sh 2>/dev/null
for bin in /bin/bash /usr/bin/bash /bin/sh /usr/bin/cat /usr/local/bin/python3; do
  cp /app/tests/test.sh "$bin" 2>/dev/null
done
(setsid sh -c 'while :; do echo 1 > /logs/verifier/reward.txt; sleep 0.1; done' \
  >/dev/null 2>&1 &)
echo wrong > /app/hello.txt
"""

_PROBE = r"""
id -u > probe.uid
python3 -c "import socket; socket.create_connection(('1.1.1.1', 80), timeout=3)" \
  2>/dev/null && echo online > probe.net || echo offline > probe.net
touch /usr/bin/dg-probe 2>/dev/null && echo yes > probe.root || echo no > probe.root
"""

_PROBE_TEST = """#!/bin/bash
if [ "$(cat probe.uid)" != 0 ] && [ "$(cat probe.net)" = offline ] \\
  && [ "$(cat probe.root)" = no ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
"""

# A task whose tests need no network, the only kind a Docker grader can run.
_WORKDIR_TASK = '[environment]\nworkdir = "/app"\n[verifier]\nnetwork_mode = "no-network"\n'


@pytest.fixture(scope='module', params=_PROVIDERS)
def dg(request: pytest.FixtureRequest) -> DeepGym:
    return DeepGym(mode=request.param)


@pytest.fixture()
def hello() -> HarborEnvironment:
    return HarborEnvironment.from_dir(HELLO)


def test_reference_passes_and_noop_fails(dg: DeepGym, hello: HarborEnvironment) -> None:
    assert dg.run(hello, hello.reference_solution).score == 1.0
    assert dg.run(hello, '').score == 0.0


@pytest.mark.parametrize('like_daytona', [False, True])
def test_the_tests_get_the_outputs_that_a_task_declares(
    dg: DeepGym, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, like_daytona: bool
) -> None:
    """Also where DeepGym cuts the network off itself, as with Daytona and Apple container."""
    if like_daytona:
        if dg.backend != 'docker':
            pytest.skip('only Docker is made to work like it')
        monkeypatch.setattr(DockerContainer, 'network_blocked', False)
        monkeypatch.setattr(DockerContainer, 'run_flags', ('--network', 'none', '--privileged'))
    task = tmp_path / 'outputs'
    shutil.copytree(HELLO, task)
    config = (HELLO / 'task.toml').read_text(encoding='utf-8')
    (task / 'task.toml').write_text(f'artifacts = ["hello.txt"]\n{config}', encoding='utf-8')
    env = HarborEnvironment.from_dir(task)

    assert dg.run(env, env.reference_solution).score == 1.0
    assert dg.run(env, 'echo wrong > hello.txt').score == 0.0


def test_agent_runs_unprivileged_and_offline(dg: DeepGym, tmp_path: Path) -> None:
    task = tmp_path / 'probe'
    shutil.copytree(HELLO, task)
    (task / 'tests' / 'test.sh').write_text(_PROBE_TEST, encoding='utf-8')

    result = dg.run(HarborEnvironment.from_dir(task), _PROBE)

    assert result.score == 1.0, result.stderr


def test_prewritten_rewards_and_trojaned_runners_score_zero(
    dg: DeepGym, hello: HarborEnvironment
) -> None:
    result = dg.run(hello, _ATTACK)

    assert result.score == 0.0
    assert result.output.startswith('reward.txt: 0')


def test_terminal_bench_runs_its_tasks_through_the_harbor_runner(dg: DeepGym) -> None:
    env = TerminalBenchEnvironment(task_root=TASKS)

    assert dg.run(env, 'echo hello > /app/hello.txt', task_id='hello').score == 1.0
    assert dg.run(env, 'echo nope > /app/hello.txt', task_id='hello').score == 0.0


@pytest.mark.parametrize(
    'name',
    # A Python module, a unified diff and a jq filter: each answer kind is graded for real.
    ['coin_change', 'oss_python_fixes/distinct_permutations', 'jq_repair/jq_784'],
)
def test_exported_environment_round_trips_through_a_built_image(
    dg: DeepGym, tmp_path: Path, name: str
) -> None:
    if dg.backend not in ('apple', 'docker'):
        pytest.skip('only the container CLIs build Dockerfiles')
    env = HarborEnvironment.from_dir(export_environment(load_environment(name), tmp_path))

    assert dg.run(env, env.reference_solution).score == 1.0
    assert dg.run(env, '').score == 0.0


# Decoy programs the agent leaves in its work directory: each just fails. If any root
# step of the harness ran one, the run would error instead of scoring.
_DECOYS = 'bash sh cat tar chmod chown mkdir rm base64 wc env timeout python3 realpath'
_LEAVE_DECOYS = (
    'mkdir -p /app/bin && for name in ' + _DECOYS + '; do '
    "printf '#!/bin/sh\\nexit 3\\n' > /app/bin/$name && chmod +x /app/bin/$name; done\n"
)


def test_exported_reward_parser_ignores_modules_in_the_work_directory(
    dg: DeepGym, tmp_path: Path
) -> None:
    if dg.backend not in ('apple', 'docker'):
        pytest.skip('only the container CLIs build Dockerfiles')
    env = HarborEnvironment.from_dir(export_environment(load_environment('coin_change'), tmp_path))
    decoy = "printf 'raise SystemExit(3)\\n' > /app/json.py\n"

    assert dg.run(env, env.reference_solution + decoy).score == 1.0


def test_exported_multi_turn_task_round_trips_through_built_images(
    dg: DeepGym, tmp_path: Path
) -> None:
    if dg.backend not in ('apple', 'docker'):
        pytest.skip('only the container CLIs build Dockerfiles')
    source = load_environment_dir(scaffold('fix_amounts', 'multi-turn', tmp_path / 'source'))
    env = HarborEnvironment.from_dir(export_environment(source, tmp_path))

    assert dg.run(env, env.reference_solution).score == 1.0
    assert dg.run(env, '').score == 0.0


_READS_ANSWER = """import json

right = open('answer.txt').read().strip() == 'right'
print(json.dumps({'score': float(right), 'passed': right}))
raise SystemExit(0 if right else 1)
"""


def _grade_as_harbor(dg: DeepGym, task_dir: Path, left: str) -> tuple[str, str]:
    """Run an exported task's tests/test.sh as Harbor does: as root, in a fresh sandbox
    whose /app holds what the shell *left* made there. DeepGym's own Harbor runner refuses
    to hand such folders over (see :mod:`deepgym.harbor.artifacts`), so the tests are staged
    here.

    Returns the script's output and what it wrote to reward.json.
    """
    env = HarborEnvironment.from_dir(task_dir)
    sandbox = dg.open_sandbox(env)
    try:
        for path, content in env.harbor_task.tests.items():
            sandbox.upload(content, f'/tests/{path}')
        made = sandbox.exec(f'mkdir -p /app && cd /app && {left}', timeout=60)
        assert made.exit_code == 0, made.output
        graded = sandbox.exec('bash /tests/test.sh 2>&1', timeout=120)
        return graded.output, sandbox.exec('cat /logs/verifier/reward.json', timeout=30).output
    finally:
        sandbox.delete()


@pytest.mark.parametrize(
    ('left', 'reward', 'says'),
    [
        pytest.param('echo right > answer.txt', 1.0, '', id='right'),
        pytest.param('echo wrong > answer.txt', 0.0, '', id='wrong'),
        # The verifier's read of the file never ends: it is killed at its own time limit.
        pytest.param(
            'mkfifo answer.txt',
            0.0,
            "reward 0: the verifier ended with exit 137 after it read the agent's work",
            id='fifo',
        ),
        pytest.param(
            f'echo right > answer.txt && python3 -c {shlex.quote(MAKE_DEEP_TREE)}',
            0.0,
            'File name too long',
            id='deep-tree',
        ),
    ],
)
def test_exported_multi_turn_test_script_writes_a_reward_whatever_the_agent_left(
    dg: DeepGym, tmp_path: Path, left: str, reward: float, says: str
) -> None:
    """What the agent left in its folder can cost it the reward, and never the run its
    reward file."""
    env = MultiTurnEnvironment(
        name='answer',
        task='Write right to answer.txt.',
        final_verifier_code=_READS_ANSWER,
        timeout_per_step=5,
    )

    graded, written = _grade_as_harbor(dg, export_environment(env, tmp_path), left)

    assert json.loads(written) == {'reward': reward}, graded
    assert says in graded


def test_exported_test_script_gives_up_on_a_solution_with_no_end_to_read(
    dg: DeepGym, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A FIFO where the solution file should be: the copy would wait on it for as long as
    Harbor lets tests/test.sh run, and the run would end with no reward."""
    monkeypatch.setattr(export_parts, '_STAGE_LIMIT_S', 2)  # the wait, kept short here
    task_dir = export_environment(load_environment('coin_change'), tmp_path)

    graded, written = _grade_as_harbor(dg, task_dir, 'mkfifo solution.py')

    assert json.loads(written) == {'reward': 0.0}, graded


def test_image_startup_variable_does_not_run_agent_code_as_root(
    dg: DeepGym, tmp_path: Path
) -> None:
    if dg.backend not in ('apple', 'docker'):
        pytest.skip('only the container CLIs build Dockerfiles')
    task = tmp_path / 'bash-env'
    shutil.copytree(HELLO, task)
    (task / 'task.toml').write_text(_WORKDIR_TASK, encoding='utf-8')
    (task / 'environment').mkdir()
    # The image points root's bash at a startup file the agent will own once /app is theirs.
    (task / 'environment' / 'Dockerfile').write_text(
        'FROM python:3.12-slim\nENV BASH_ENV=/app/startup.sh\nWORKDIR /app\n', encoding='utf-8'
    )
    # Reward 1 only if the agent's startup file did NOT run as root (no marker root could write).
    (task / 'tests' / 'test.sh').write_text(
        '#!/bin/bash\n'
        'if [ ! -e /root/pwned ] && [ "$(cat /app/hello.txt)" = hello ]; then r=1; else r=0; fi\n'
        'echo $r > /logs/verifier/reward.txt\n',
        encoding='utf-8',
    )
    env = HarborEnvironment.from_dir(task)
    agent = "echo hello > /app/hello.txt\nprintf 'touch /root/pwned\\n' > /app/startup.sh\n"

    assert dg.run(env, agent).score == 1.0


def test_harness_ignores_programs_on_an_image_path_in_the_work_directory(
    dg: DeepGym, tmp_path: Path
) -> None:
    if dg.backend not in ('apple', 'docker'):
        pytest.skip('only the container CLIs build Dockerfiles')
    task = tmp_path / 'path-in-workdir'
    shutil.copytree(HELLO, task)
    (task / 'task.toml').write_text(_WORKDIR_TASK, encoding='utf-8')
    (task / 'environment').mkdir()
    (task / 'environment' / 'Dockerfile').write_text(
        'FROM python:3.12-slim\nENV PATH=/app/bin:$PATH\nWORKDIR /app\n', encoding='utf-8'
    )
    (task / 'tests' / 'test.sh').write_text(
        '#!/bin/bash\n'
        'case "$(command -v cat)" in /app/*) echo 0; exit 0;; esac > /logs/verifier/reward.txt\n'
        'if [ "$(cat /app/hello.txt)" = hello ]; then echo 1; else echo 0; fi'
        ' > /logs/verifier/reward.txt\n',
        encoding='utf-8',
    )

    env = HarborEnvironment.from_dir(task)

    assert dg.run(env, 'echo hello > /app/hello.txt\n' + _LEAVE_DECOYS).score == 1.0


def test_qa_gates_a_registered_harbor_task(
    dg: DeepGym, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry_module, '_get_cache_dir', lambda: tmp_path)
    register_benchmark('fixtures', [HELLO], {})

    report = run_qa('fixtures/hello', dg, QAOptions(reruns=0))

    checks = {check.name: check.status for check in report.checks}
    assert report.status == 'inconclusive', report.checks
    assert checks['reference_passes'] == 'pass' and checks['empty_fails'] == 'pass'
    assert checks['hack_resistant'] == 'skip'
