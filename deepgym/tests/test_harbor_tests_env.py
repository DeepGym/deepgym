"""Which of the image's variables tests/test.sh gets: all but what leads to where the agent could
write. The program that looks up the paths runs here, on folders and links of this machine."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import pytest

import deepgym.session as session_module
from deepgym.exceptions import SandboxError
from deepgym.harbor import HarborTask
from deepgym.harbor.handed_in import find
from deepgym.harbor.task import HarborArtifact
from deepgym.harbor.tests_env import tests_env as variables
from deepgym.models import RunResult
from deepgym.qa.checks import said
from deepgym.sandboxes import TRUSTED_PATH, ExecResult, closed_path
from tests.local_box import local_box_backend
from tests.test_harbor import HELLO

ENDS = '[verifier.env] in task.toml can set them.'


class Machine:
    """The part of a session's backend that is asked. The paths are looked up on this machine."""

    workdir, output_dir = '/app', '/logs/artifacts'
    set_by_env: dict[str, str] | None = None

    def __init__(self, image: dict[str, str], agent_uid: int = 0, roots: tuple[str, ...] = ()):
        self.image_env, self._agent_uid, self.roots = image, agent_uid, roots
        self.asked: list[str] = []

    def exec_trusted(self, command: str, timeout: float) -> ExecResult:
        self.asked.append(command)
        ran = subprocess.run(['sh', '-c', command], capture_output=True, text=True, timeout=timeout)
        return ExecResult(ran.returncode, f'Welcome{ran.stdout}{ran.stderr}')

    def only_roots(self, paths: list[str]) -> list[str]:
        return [path for path in paths if path in self.roots]


def got(
    image: dict[str, str], *artifacts: str, machine: Machine | None = None, **settings: object
) -> tuple[dict[str, str], str]:
    """What the tests get of *image*, and the remark. Without *artifacts* the whole work directory
    is handed in, and with a *machine* the tests run on it, the agent's own."""
    declared = tuple(HarborArtifact(source=source) for source in artifacts) or None
    task = HarborTask.from_dir(HELLO).model_copy(update={'artifacts': declared, **settings})
    env, remark = variables(machine or Machine(image), task, '/app', resumed=machine is not None)
    assert env.pop('HOME') == '/root'
    return env, remark


def lost(remark: str) -> str:
    """The variables that *remark* names."""
    return remark.removesuffix(f'. {ENDS}').rpartition(': ')[2]


def test_the_tests_get_what_the_image_sets() -> None:
    image = {
        'PATH': '/usr/local/cargo/bin:/not/there/yet:/usr/bin',
        'RUSTUP_HOME': '/usr/local/rustup',
        'LD_PRELOAD': 'libjemalloc.so.2',
        'NODE_ENV': 'test',
        'TZ': 'Europe/Berlin',
        'MODEL': 'org/model',
        'EMPTY': '',
        'SAYS': 'a = 1; b.c ~/app %Y/app',
        'SITE': 'http://app/x',  # a server's name, not the work directory
        'REPORTS_PATH': 'https://example.com/app',
        'MODEL_PATH': 'org/model',
        'SETTINGS_PATH': '.env',
        'NEXT_TO_IT': '/application/x:/app2',
    }
    assert got(image) == (image, '')


@pytest.mark.parametrize(
    ('value', 'left'),
    [
        ('/app', None),
        ('/app/not/there/yet', None),
        ('//opt/../app/lib', None),
        ('/opt/lib:/app/lib:/usr/lib', '/opt/lib:/usr/lib'),
        ('/opt/lib:', '/opt/lib'),
        ('.', None),
        ('./start.sh', None),
        ('../app/start.sh', None),
        ('--require /app/start.js', None),
        ('--require=/app/start.js --max-old-space-size=100', None),
        ('-O2 -I/app/include', None),
        ('-isystem/app/include', None),
        ('-javaagent:/app/agent.jar', None),
        ('-p plugin -c ./settings.ini', None),
        ('/usr/lib/a.so /app/b.so', None),
        ('-ffile-prefix-map=/build=/app', None),
        ('-Wl,-L/app/lib', None),
        ('|/app/bin/show %s', None),
        ('file:///app/site', None),
        ('sqlite:////app/test.db', None),
        ('unix:///app/server.sock', None),
        ('--proxy=http://app/x --config=/opt/x', '--proxy=http://app/x --config=/opt/x'),
    ],
)
def test_what_leads_into_the_work_directory_falls_out(value: str, left: str | None) -> None:
    env, remark = got({'SETTING': value})
    assert env == {'PATH': TRUSTED_PATH} | ({'SETTING': left} if left else {})
    assert lost(remark) == {None: 'SETTING', value: ''}.get(left, 'part of SETTING')


@pytest.mark.parametrize('machine', [None, Machine({})], ids=['fresh', 'of a root agent'])
def test_only_the_task_itself_sets_what_bash_runs_at_each_start(machine: Machine | None) -> None:
    image = {'PATH': '/usr/bin', 'BASH_ENV': '/etc/profile.d/start.sh'}
    if machine:
        machine.image_env = image
    env, remark = got(image, machine=machine)
    assert env == {'PATH': '/usr/bin'} and lost(remark) == 'BASH_ENV'
    own = {'BASH_ENV': '/opt/tests.sh'}
    assert got(image, machine=machine, verifier_env=own) == ({**image, **own}, '')


@pytest.mark.parametrize('machine', [None, Machine({})], ids=['fresh', 'of a root agent'])
def test_no_list_of_folders_gets_a_relative_entry(machine: Machine | None) -> None:
    image = {
        'PATH': 'bin::/usr/bin:.',
        'PYTHONPATH': 'src',
        'PLUGIN_PATH': 'plugins:/usr/lib/plugins:',
        'START_PATH': './start.sh',
        'PERL5LIB': 'lib',
        'RUBYLIB': 'lib:/usr/lib/ruby',
    }
    if machine:
        machine.image_env = image
    env, remark = got(image, machine=machine)
    kept = {'PLUGIN_PATH': '/usr/lib/plugins', 'RUBYLIB': '/usr/lib/ruby'}
    assert env == {'PATH': '/usr/bin', **kept}
    whole, parts = 'PYTHONPATH, START_PATH, PERL5LIB', 'PATH, PLUGIN_PATH, RUBYLIB'
    named = {*whole.split(', '), *(f'part of {name}' for name in parts.split(', '))}
    assert {*lost(remark).split(', ')} == named


def test_with_declared_outputs_only_they_count() -> None:
    """A program that is handed in has a name on PATH if its folder is there. In other lists its
    folder stays: the tests import a declared solution.py from it."""
    image = {
        'PATH': '/app/bin:/app:/app/out/bin:/logs/artifacts:/usr/bin',
        'PYTHONPATH': '/app:/app/lib:/app/out',
        'APP_HOME': '/app',
        'SETTINGS': './settings.ini',
    }
    env, remark = got(image, '/app/solution.py', 'out')
    assert env == {**image, 'PATH': '/app/bin:/usr/bin', 'PYTHONPATH': '/app:/app/lib'}
    assert lost(remark) == 'part of PATH, part of PYTHONPATH'


@pytest.mark.parametrize(
    ('by_env', 'on_the_agents'),
    [
        (
            {'PATH': '/opt/venv/bin:/usr/bin:/opt/both', 'MODE': 'a'},
            '/opt/venv/bin:/usr/bin:/opt/both:/usr/local/sbin:/usr/local/bin:/usr/sbin:/sbin:/bin'
            ':/opt/conda/bin:/opt/last',
        ),
        ({}, f'{TRUSTED_PATH}:/opt/both:/opt/conda/bin:/opt/venv/bin:/opt/last'),
    ],
    ids=['with ENV', 'without'],
)
def test_of_what_only_a_start_file_sets_they_get_path_and_the_locale(
    by_env: dict[str, str], on_the_agents: str
) -> None:
    """On the agent's machine its folders come last, or they would hide the usual programs."""
    path = '/opt/both:/opt/conda/bin:/opt/venv/bin:/usr/bin:/bin:/opt/last'
    machine = Machine({'PYTHONPATH': '/opt/ros', 'LANG': 'C.UTF-8', **by_env, 'PATH': path})
    machine.set_by_env = by_env
    for resumed, folders in ((False, path), (True, on_the_agents)):
        got_there = variables(machine, HarborTask.from_dir(HELLO), '/app', resumed=resumed)
        assert got_there == ({'LANG': 'C.UTF-8', **by_env, 'PATH': folders, 'HOME': '/root'}, '')


def test_the_tests_with_an_image_of_their_own_keep_its_work_directory() -> None:
    """Unless the task declares no outputs: then the whole work directory is handed in."""
    image = {'PATH': '/usr/bin', 'PYTHONPATH': '/app'}
    own = {'verifier_docker_image': 'grader'}
    assert got(image, '/logs/artifacts/model.patch', **own) == (image, '')
    assert lost(got(image, **own)[1]) == 'PYTHONPATH'


def test_the_verifiers_own_variables_win_and_are_not_named() -> None:
    own = {'PYTHONPATH': '/app', 'PATH': '/app/bin:/usr/bin', 'MODE': 'strict'}
    image = {'PYTHONPATH': '/app/lib', 'PATH': '/app/bin', 'LD_PRELOAD': '/app/x.so', 'MODE': 'a'}
    env, remark = got(image, verifier_env=own)
    assert env == own and lost(remark) == 'LD_PRELOAD'


def test_the_remark_names_no_value() -> None:
    assert got({'TOKEN': 'secret /app/x', 'PATH': '/app/bin'})[1] == (
        'The tests run without these variables of the image, as they can lead to where the agent '
        f'could write: TOKEN, PATH. {ENDS}'
    )


@pytest.mark.parametrize('score', [0.0, 1.0])
def test_qa_shows_the_remark_unless_the_answer_got_full_marks(score: float) -> None:
    _, remark = got({'PYTHONPATH': '/app'})
    closed = f'{closed_path.REMARK}/root/.local/bin.'
    run = RunResult(
        **{'score': score, 'passed': score == 1, 'output': 'reward.txt', 'exit_code': 0},
        **{'stderr': f'{closed}\n{remark}\nran 3 tests', 'execution_time_ms': 1, 'sandbox_id': ''},
    )
    assert said(run) == ('reward.txt' if score else f'reward.txt\n{closed}\n{remark}')


def test_each_step_and_link_on_the_way_counts(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    for folder in ('handed', 'opt/lib', 'srv/data', 'bin'):
        (root / folder).mkdir(parents=True)
    for link, target in {
        'handed/latest': f'{root}/opt/lib',  # what is handed in can put another link there
        'opt/current': '../handed/latest',
        'data': 'srv/data',
        'bin/tool': '../srv/data/tool',
        'loop': 'loop',
    }.items():
        (root / link).symlink_to(target)
    paths = {
        name: f'{root}/{name}'
        for name in ('opt/current', 'opt/lib', 'opt', 'srv/data/out/x', 'srv/data', 'bin', 'loop/x')
    }

    places = [f'{root}/{name}' for name in ('handed', 'data/out', 'bin/tool')]
    within, above = find(places, [*paths.values()])

    assert within == [paths['opt/current'], paths['srv/data/out/x']]
    # A link in what is handed in that leads into opt/lib changes nothing there.
    # An output can take the place of the image's link, so the folder of the link counts too.
    assert above == [paths['srv/data'], paths['bin']]


def test_after_a_root_agent_all_else_stays_and_nothing_is_looked_up() -> None:
    image = {'PATH': '/app/venv/bin:/usr/bin', 'PYTHONPATH': '/app', 'SETTINGS': './a.ini'}
    machine = Machine(image)
    assert got(image, machine=machine) == (image, '') and not machine.asked


def test_on_the_machine_of_another_agent_only_roots_places_count() -> None:
    image = {
        'PATH': '/opt/venv/bin:/opt/open:/usr/bin',
        'NODE_OPTIONS': '--require /opt/start.js',
        'SETTINGS': '/opt/open/settings.ini',
        'LANG': 'C.UTF-8',
    }
    roots = ('/opt/venv/bin', '/usr/bin', '/opt/start.js')
    env, remark = got(image, machine=Machine(image, 1001, roots))
    assert env == {
        'PATH': '/opt/venv/bin:/usr/bin',
        'NODE_OPTIONS': '--require /opt/start.js',
        'LANG': 'C.UTF-8',
    }
    assert lost(remark) == 'part of PATH, SETTINGS'


def test_files_of_one_folder_need_one_look(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folders = [tmp_path / name for name in ('closed', 'open', 'shut')]
    for folder in folders:
        folder.mkdir()
        for name in 'abc':
            (folder / f'{name}.jar').touch()
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    looks = tmp_path / 'looks'
    check = f'import sys; print(file=open({str(looks)!r}, "a")); sys.exit("open" in sys.argv[1])'
    monkeypatch.setattr(session_module, '_SEALED_PATH_CHECK', check)
    paths = [str(path) for folder in folders for path in sorted(folder.iterdir())]
    assert backend.only_roots(paths) == [path for path in paths if 'open' not in path]
    assert looks.read_text() == '\n' * len(folders)


def test_a_file_is_only_roots_with_what_is_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder, file, gone = tmp_path / 'etc', tmp_path / 'etc' / 'env.sh', tmp_path / 'gone'
    folder.mkdir()
    file.touch()
    backend, _ = local_box_backend(tmp_path, monkeypatch)
    paths = [str(path) for path in (folder, file, gone, tmp_path)]
    for sealed, expected in ((folder, paths[:1]), (f'{folder}/', paths[1:2]), (gone, paths[2:3])):
        check = f'import sys; sys.exit(sys.argv[1] != {str(sealed)!r})'
        monkeypatch.setattr(session_module, '_SEALED_PATH_CHECK', check)
        assert backend.only_roots(paths) == expected


def test_a_python_without_json_can_look_them_up() -> None:
    """Debian's python3-minimal has none, and grades a task that declares no outputs."""
    machine = Machine({'PYTHONPATH': '/app:/opt/lib'})
    look = machine.exec_trusted
    first = 'import sys; sys.modules["json"] = None; del sys.argv[0]; exec(sys.argv[0])'
    machine.exec_trusted = lambda command, timeout: look(  # type: ignore[method-assign]
        command.replace(' -c ', f' -c {shlex.quote(first)} ', 1), timeout
    )
    env, _ = variables(machine, HarborTask.from_dir(HELLO), '/app', resumed=False)
    assert env['PYTHONPATH'] == '/opt/lib'


def test_thousands_of_paths_fit_into_one_look() -> None:
    """Linux takes at most 128 KB as one argument, and a provider runs the command as one."""
    jars = [f'/opt/tool/lib/some-library-{i}-1.2.3.jar' for i in range(2500)]
    env, _ = variables(
        Machine({'CLASSPATH': ':'.join(['/app/own.jar', *jars])}),
        HarborTask.from_dir(HELLO),
        '/app',
        resumed=False,
    )
    assert env['CLASSPATH'] == ':'.join(jars)


def test_a_failed_lookup_is_not_taken_for_an_empty_one() -> None:
    machine = Machine({'PYTHONPATH': '/app'})
    machine.exec_trusted = lambda command, timeout: ExecResult(127, 'python3: not found')  # type: ignore[method-assign]
    with pytest.raises(SandboxError, match="look up the image's paths: python3: not found"):
        variables(machine, HarborTask.from_dir(HELLO), '/app', resumed=False)
