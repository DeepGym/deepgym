"""The image's python3: the oldest one that a run takes can load each file that it starts there, and
the setup refuses any other before the agent acts."""

from __future__ import annotations

import ast
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import deepgym
from deepgym import DeepGym, core, image_python
from deepgym.cli_relay_poll import polling
from deepgym.cli_runtime import _POLL
from deepgym.file_listing import LISTING_SCRIPT
from deepgym.harbor import HarborTask
from deepgym.image_python import GYM_PYTHON, HARBOR_PYTHON, ImagePython, new_enough, source_of
from deepgym.judge import _LOOPBACK_UP_THEN_EXEC, SANDBOX_SETUP
from deepgym.models import HarborConditions, MultiTurnEnvironment
from deepgym.other_ways import OTHER_WAYS
from deepgym.own_print import _LOOK
from deepgym.sandboxes.setpriv import must_start
from deepgym.session import _LOOPBACK_UP_THEN_SLEEP, _WRITE_AS_AGENT, SandboxBackend
from deepgym.solution_runtime import _PROCESS_1
from deepgym.verifier_template import prepare_verifier
from deepgym.whose_code import WHOSE_CODE
from tests.harbor_folder_support import graded
from tests.http_app import tool
from tests.test_harbor import HELLO
from tests.test_harbor_collect import OUTPUT, WORKS, hooks, left
from tests.test_sandboxes import _DAYTONA_USERS, _USERS, FakeSandbox, _daytona_client
from tests.test_setpriv import proofs

# What a Harbor task starts, with a CLI as its agent too, and what only a gym does.
HARBOR = (
    '_cli_protect.py', '_cli_relay_worker.py', '_cli_worker.py', '_pid_namespace.py', '_room.py',
    '_shared_memory.py', 'factory/second_ai_search.py', 'harbor/artifacts.py',
    'harbor/collect_runner.py', 'harbor/handed_in.py', 'harbor/report_reader.py',
    'harbor/workdir_links.py', 'qa/changed_sources.py', 'sandboxes/cli_unpack.py',
    'sandboxes/closed_path.py', 'sandboxes/sealed_path.py',
)  # fmt: skip
GYM = ('_http_request.py', 'harbor/reward_script.py', 'solution_runtime.py', 'workdir_unpack.py')
STOP = ('_pid_namespace.py', '_shared_memory.py')
# What came with Python 3.8 and 3.9, and is written out in these files.
LATER = {
    'cache', 'is_relative_to', 'missing_ok', 'removeprefix', 'removesuffix',
    'waitstatus_to_exitcode',
}  # fmt: skip


def run(command: str, path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """*command* with this Python as its python3, or with the one in the folder *path*."""
    if path is None:
        command = command.replace('python3', shlex.quote(sys.executable), 1)
    env = {'PATH': f'{path or ""}:/usr/bin:/bin'}
    return subprocess.run(['bash', '-c', command], env=env, capture_output=True, text=True)


def stand_in(folder: Path, first: str) -> Path:
    """*folder* with a python3 that runs the line *first* before the code that it is given."""
    python = folder / 'python3'
    python.write_text(
        f'#!{sys.executable}\nimport sys\n{first}\nat = sys.argv.index("-c") + 1\n'
        'code, sys.argv[1:] = sys.argv[at], sys.argv[at + 1 :]\nexec(code)\n'
    )
    python.chmod(0o755)
    return folder


# ---------------------------------------------------------------------------
# Files that an old Python can read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('source', 'oldest'),
    [
        *(pytest.param(source_of(name), HARBOR_PYTHON, id=name) for name in HARBOR),
        *(pytest.param(source_of(name), GYM_PYTHON, id=name) for name in GYM),
        pytest.param(image_python._LOAD, HARBOR_PYTHON, id='the one that loads them'),
        pytest.param(_LOOPBACK_UP_THEN_SLEEP, HARBOR_PYTHON, id='a network of its own'),
        pytest.param(_POLL + polling(1, 1, ['1'], ['2'], []), HARBOR_PYTHON, id='a look at a CLI'),
        pytest.param(_WRITE_AS_AGENT, GYM_PYTHON, id='a file for the agent'),
        pytest.param(_LOOPBACK_UP_THEN_EXEC, GYM_PYTHON, id="the judge's network"),
        pytest.param(_PROCESS_1.format(program='', number=1), GYM_PYTHON, id='its first process'),
        pytest.param(LISTING_SCRIPT, GYM_PYTHON, id='the list of files'),
        pytest.param(prepare_verifier('return 1.0'), GYM_PYTHON, id="a verifier's frame"),
        pytest.param(WHOSE_CODE + OTHER_WAYS + _LOOK, GYM_PYTHON, id='who prints its verdict'),
    ],
)
def test_the_oldest_python_can_read_what_an_image_runs(
    source: str, oldest: tuple[int, int]
) -> None:
    nodes = [*ast.walk(ast.parse(source, feature_version=oldest))]
    named = {node.attr for node in nodes if isinstance(node, ast.Attribute)}
    named |= {node.arg for node in nodes if isinstance(node, ast.keyword)}
    assert not named & LATER
    # Before 3.10, Python stops at a type such as ``int | None`` unless types are postponed.
    typed = any(getattr(node, 'returns', getattr(node, 'annotation', None)) for node in nodes)
    assert not typed or 'from __future__ import annotations\n' in source


def test_each_file_that_a_session_starts_is_among_them() -> None:
    called = re.compile(r"""_standalone\(\s*['"]([^'"]+)""")
    sources = Path(deepgym.__file__).parent.rglob('*.py')
    started = {name for path in sources for name in called.findall(path.read_text('utf-8'))}
    assert 'harbor/artifacts.py' in started and started <= {*HARBOR, *GYM}


# ---------------------------------------------------------------------------
# What the setup tries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(('version', 'taken'), [((3, 7, 17), False), ((3, 8, 0), True)])
def test_an_older_python_is_refused_with_both_versions(
    tmp_path: Path, version: tuple[int, int, int], taken: bool
) -> None:
    has = stand_in(tmp_path, f'sys.version_info = {version}')
    said = 'the image has Python 3.7.17, and this run needs 3.8 or later\n'
    checked = run(new_enough(GYM_PYTHON), has)
    assert (checked.returncode, checked.stderr) == ((0, '') if taken else (1, said))
    # The judge's setup, up to where it looks who it runs as.
    judge = run(SANDBOX_SETUP.partition('\nif [ "$(id -u)"')[0] + '\necho went on', has)
    assert (judge.stdout, judge.stderr) == (('went on\n', '') if taken else ('', said))


@pytest.mark.parametrize('scripts', [HARBOR, GYM])
def test_the_setup_loads_each_file_and_runs_none(scripts: tuple[str, ...], tmp_path: Path) -> None:
    runtime = tmp_path / 'deepgym_solution.py'
    runtime.write_text(source_of('solution_runtime.py'), 'utf-8')
    done = run(ImagePython(scripts=scripts).load(str(runtime)))
    assert (done.returncode, done.stdout, done.stderr) == (0, '', '')


def test_a_file_that_does_not_load_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime = tmp_path / 'deepgym_solution.py'
    runtime.write_text('import gone_too', 'utf-8')
    needs = ImagePython(scripts=('_room.py', 'solution_runtime.py'))
    said = "it can't load deepgym/{}: ModuleNotFoundError: No module named '{}'\n"
    assert run(needs.load(str(runtime))).stderr == said.format('solution_runtime.py', 'gone_too')
    # A sandbox without a user for the answer has no such file.
    assert run(needs.load(None)).returncode == 0
    monkeypatch.setattr(image_python, 'source_of', lambda script: 'import gone')
    done = run(needs.load(str(runtime)))
    assert (done.returncode, done.stderr) == (1, said.format('_room.py', 'gone'))


@pytest.mark.parametrize(
    ('script', 'lacks', 'code'),
    [
        ('_http_request.py', '_ssl', 0),  # Only a tool for https needs it.
        ('harbor/artifacts.py', 'zlib', 1),  # Each output is packed with it.
        ('harbor/collect_runner.py', '_ctypes', 1),  # It finds what a hook leaves running with it.
        ('_pid_namespace.py', '_ctypes', 0),  # A Python since 3.9 needs none of it.
        # A task without outputs needs these two, and Debian's python3-minimal has no json.
        ('harbor/handed_in.py', 'json', 0),
        ('harbor/workdir_links.py', 'json', 0),
    ],
)
def test_a_python_that_was_built_without_a_part(
    tmp_path: Path, script: str, lacks: str, code: int
) -> None:
    has = stand_in(tmp_path, f'sys.modules["{lacks}"] = None')
    done = run(ImagePython(scripts=(script,), users=()).load(None), has)
    assert (done.returncode, lacks in done.stderr) == (code, bool(code))


def test_json_is_asked_for_where_a_verifier_starts_python() -> None:
    assert "'import json'" in ImagePython().load(None)
    assert 'import json' not in ImagePython(users=('agent',)).load(None)


def test_the_setup_asks_for_the_version_first_and_loads_as_root_before_others_start() -> None:
    needs = ImagePython(scripts=('_room.py', 'solution_runtime.py'), users=('agent',))
    box = FakeSandbox(network_blocked=True, answers=[_DAYTONA_USERS])
    SandboxBackend(box, needs=needs)
    setup, check = (shlex.split(box.commands[at])[-1] for at in (0, -1))
    assert setup.startswith(f'set -eu\n{new_enough(GYM_PYTHON)}\n')
    load = must_start("image's python3", needs.load('/opt/deepgym-runtime/deepgym_solution.py'))
    assert check.startswith(load)
    started = [(user, command.rpartition(' -- ')[2]) for user, command in proofs(box)]
    assert started == [('agent', 'python3 -I -S -c pass'), ('verifier', 'sh -c :')]


# ---------------------------------------------------------------------------
# What each run needs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('given', 'scripts'),
    [
        ({}, ()),
        ({'tools': (tool('http://127.0.0.1:1'),), 'allowed_actions': {'tool', 'done'}},
         ('_http_request.py',)),
        ({'stop_agent_before_grading': True}, STOP),
        ({'final_verifier_code': 'import deepgym_solution'}, ('solution_runtime.py',)),
        ({'final_verifier_code': '', 'step_verifier_code': 'import deepgym_solution'},
         ('solution_runtime.py',)),
    ],
)  # fmt: skip
def test_what_a_session_needs(given: dict[str, object], scripts: tuple[str, ...]) -> None:
    env = MultiTurnEnvironment(**{'task': 't', 'final_verifier_code': 'print(1)', **given})
    assert ImagePython.for_session(env) == ImagePython((3, 8), scripts, ('agent', 'verifier'))


def test_a_session_without_a_verifier_has_no_score_to_protect() -> None:
    env = MultiTurnEnvironment(
        task='t', tools=(tool('http://127.0.0.1:1'),), allowed_actions={'tool', 'done'}
    )
    assert ImagePython.for_session(env) == ImagePython((3, 7), users=())


def conditions(user: str = 'dgagent', **more: object) -> HarborConditions:
    return HarborConditions(
        agent_user=user, agent_network=False, process_context='isolated', **more
    )


@pytest.mark.parametrize(
    ('update', 'agents', 'scripts'),
    [
        ({}, None, ('harbor/workdir_links.py',)),
        ({}, conditions(), ('harbor/workdir_links.py',)),
        (OUTPUT, None, ('harbor/artifacts.py',)),
        ({'artifacts': []}, conditions('dev'), ('harbor/artifacts.py',)),
        # The machine itself goes on into grading, so nothing is handed over.
        ({'artifacts': []}, conditions('dev', snapshot_mode='full'),
         ('harbor/workdir_links.py', *STOP)),
        ({'verifier_workdir': '/elsewhere'}, conditions('root', snapshot_mode='full'),
         ('harbor/workdir_links.py',)),
        ({'verifier_workdir': '/elsewhere'}, None, ('harbor/artifacts.py',)),
        ({'verifier_workdir': '/app'}, None, ('harbor/workdir_links.py',)),
        (hooks({'command': 'x'}, **OUTPUT), None, ('harbor/artifacts.py',)),
        (hooks({'command': 'x'}, **OUTPUT), conditions(),
         ('harbor/artifacts.py', 'harbor/collect_runner.py', *STOP)),
        (hooks({'command': 'x'}, **OUTPUT), conditions('root'),
         ('harbor/artifacts.py', 'harbor/collect_runner.py')),
        ({}, conditions('app:app', snapshot_mode='full'), ('harbor/workdir_links.py', *STOP)),
        ({}, conditions('root', snapshot_mode='full'), ('harbor/workdir_links.py',)),
        ({}, conditions('0:0', snapshot_mode='full'), ('harbor/workdir_links.py',)),
    ],
)  # fmt: skip
def test_what_a_harbor_task_needs(
    update: dict[str, object], agents: HarborConditions | None, scripts: tuple[str, ...]
) -> None:
    task = HarborTask.model_validate({**HarborTask.from_dir(HELLO).model_dump(), **update})
    # Only outputs that are handed over start python3 as a user who isn't root.
    users = ('agent',) if 'harbor/artifacts.py' in scripts else ()
    needs = ImagePython.for_harbor(task, '/app', agents)
    assert needs == ImagePython((3, 7), ('harbor/handed_in.py', *scripts), users)


def loaded(commands: list[str]) -> list[str]:
    """The files of this library that the setup loaded."""
    [check] = [command for command in commands if 'cannot work here' in command]  # one call only
    while not check.startswith('said=$('):  # each shell on the way there is a layer of quotes
        check = shlex.split(check)[-1]
    start = check.partition('said=$(')[2].partition(' 2>&1) || ')[0]
    return [word[8:] for word in shlex.split(start)[5::2] if word.startswith('deepgym/')]


@pytest.mark.parametrize('mode', ['daytona', 'docker'])
def test_a_sessions_sandbox_loads_what_its_gym_needs(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    env = MultiTurnEnvironment(
        task='t', final_verifier_code='print(1)', stop_agent_before_grading=True
    )
    if mode == 'daytona':
        dg, client = _daytona_client(monkeypatch)
        dg.session(env)
        commands = client.boxes[0].events
    else:
        box = FakeSandbox(network_blocked=True, answers=[_USERS])
        monkeypatch.setattr(core, 'check_provider', lambda provider: None)
        monkeypatch.setattr(core, 'open_sandbox', lambda *args: box)
        DeepGym(mode=mode).session(env)
        commands = box.commands
    assert loaded(commands) == [*STOP]


def test_both_sandboxes_of_a_harbor_task_load_what_they_need(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    agents = left(WORKS)
    whole = HarborTask.model_validate({
        **HarborTask.from_dir(HELLO).model_dump(), **hooks({'command': 'x'}, **OUTPUT)
    })  # fmt: skip
    _, grader = graded(local_dg, monkeypatch, agents, dict(whole))
    both = ['harbor/handed_in.py', 'harbor/artifacts.py']
    assert loaded(agents.commands) == [*both, 'harbor/collect_runner.py', *STOP]
    assert loaded(grader.commands) == both
