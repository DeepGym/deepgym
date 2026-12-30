"""Shared fixtures for the DeepGym test suite."""

import tests.home_guard  # noqa: F401  # isort: skip  # first: DeepGym comes in with the run's HOME
import ast
import gc
import os
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import solution_runtime
from deepgym.core import DeepGym
from deepgym.models import Environment
from deepgym.sandboxes import ExecResult
from tests.console_client import make_client
from tests.http_app import App
from tests.live_providers import live
from tests.sdk_stubs import FAKE_KEY

# bare_host; the run's HOME; what Ctrl-C leaves; fixed_project
pytest_plugins = [
    'tests.host_fixtures',
    'tests.home_guard',
    'tests.left_threads',
    'tests.source_repo',
]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ENVS_DIR = Path(__file__).resolve().parent.parent / 'src' / 'deepgym' / 'envs'

SORTING_DIR = ENVS_DIR / 'python_sorting'
TWO_SUM_DIR = ENVS_DIR / 'two_sum'
STRING_DIR = ENVS_DIR / 'string_manipulation'


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def fresh_solution_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start each test as a fresh verifier: no solution code run yet, no call cut off, no
    preflight done, no watcher started, and told what the test sets. Its watcher and modules
    would live as long as this process, so they end with the test."""
    monkeypatch.setattr(solution_runtime, '_TOLD', os.environ)
    monkeypatch.setattr(solution_runtime, '_consulted', False)
    monkeypatch.setattr(solution_runtime, '_cut_off', False)
    monkeypatch.setattr(solution_runtime, '_preflight_passed', False)
    monkeypatch.setattr(solution_runtime, '_clock', solution_runtime._Clock())
    monkeypatch.setattr(solution_runtime, '_watcher', None)
    monkeypatch.setattr(solution_runtime, '_announced', False)
    yield
    solution_runtime._end_modules()
    solution_runtime._stop_watcher()


@pytest.fixture(scope='session')
def limit_of_one_cpu(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The file in which Linux says to a container that it may use one CPU."""
    limit = tmp_path_factory.mktemp('container') / 'cpu.max'
    limit.write_text('100000 100000\n')
    return limit


@pytest.fixture(autouse=True)
def two_judges_at_once(limit_of_one_cpu: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """QA starts two judges at once for each CPU. If all workers of a test run do so side by side,
    the machine runs out of memory, and the kernel kills one of them."""
    monkeypatch.setattr('deepgym.solution_runtime._CPU_QUOTA', limit_of_one_cpu)


@pytest.fixture
def one_cpu() -> Iterator[None]:
    """All that this thread starts shares one CPU."""
    cpus = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {random.choice([*cpus])})
    yield
    os.sched_setaffinity(0, cpus)


@pytest.fixture
def no_garbage_collection() -> Iterator[None]:
    """For a test whose alarm or Ctrl-C raises an error in the test's own process. Python drops an
    error that is raised in the callback of a weak reference, and a collection of what other tests
    left behind calls many of them."""
    gc.disable()
    yield
    gc.enable()


@pytest.fixture(autouse=True)
def no_anthropic_workspace(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test with no Anthropic workspace or endpoint configured, whatever the
    developer's shell exports, so a client is made the same way on every machine. An
    opted-in live test keeps both: the real key it runs on may need its workspace named."""
    if request.node.get_closest_marker('live_agents') is None:
        monkeypatch.delenv('ANTHROPIC_WORKSPACE_ID', raising=False)
        monkeypatch.delenv('ANTHROPIC_BASE_URL', raising=False)


@pytest.fixture(autouse=True)
def no_daytona_key(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test with no Daytona key unless the run names daytona, whatever the
    developer's shell exports. A client in auto mode picks Daytona when it sees a key, so
    an ordinary test would create a paid sandbox. An opted-in live agent test keeps the
    key it runs on."""
    if not live('daytona') and request.node.get_closest_marker('live_agents') is None:
        monkeypatch.delenv('DAYTONA_API_KEY', raising=False)


@pytest.fixture(autouse=True)
def builds_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the record of every build a test runs in the test's own folder, never in the
    developer's ``~/.deepgym/builds``, and return that folder."""
    directory = tmp_path / 'builds'
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(directory))
    return directory


@pytest.fixture(autouse=True)
def manifest_cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Start each test as a new process that has resolved no image, keeping the image
    manifests it fetches in the test's own folder, never in the developer's
    ``~/.deepgym/image-manifests``, and return that folder."""
    directory = tmp_path / 'image-manifests'
    monkeypatch.setattr('deepgym.sandboxes.manifest_cache.folder', lambda: directory)
    monkeypatch.setattr('deepgym.sandboxes.registry._resolved', {})
    return directory


@pytest.fixture
def parser_trips(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Let DeepGym's first ``ast.parse`` of each source fail as Python 3.11.0 to 3.11.7 can while
    another thread parses, and return the sources it failed for."""
    tripped = []

    def trips_once(source: str, *args: object, **kwargs: object) -> ast.AST:
        if source not in tripped:
            tripped.append(source)
            raise SystemError('AST constructor recursion depth mismatch (before=36, after=32)')
        return ast.parse(source, *args, **kwargs)

    tripping = types.SimpleNamespace(**vars(ast) | {'parse': trips_once})
    for module in ('verifier_template', 'adversarial'):  # Not pytest's, which parses too.
        monkeypatch.setattr(f'deepgym.{module}.ast', tripping)
    return tripped


@pytest.fixture
def serve() -> Iterator[Callable[..., object]]:
    """Start stand-in model APIs (:class:`tests.cli_relay_stand_ins.Upstream`) for a test, and
    stop them after it."""
    from tests.cli_relay_stand_ins import Upstream

    started: list[Upstream] = []

    def start(respond: Callable[..., None], tls: tuple[Path, Path] | None = None) -> Upstream:
        started.append(Upstream(respond, tls))
        return started[-1]

    yield start
    for upstream in started:
        upstream.server.shutdown()
        upstream.server.server_close()


@pytest.fixture
def digit_limit() -> Iterator[None]:
    """Python's default limit on printing ints in decimal, which importing deepgym's
    solution runtime lifts for the whole process."""
    if not hasattr(sys, 'set_int_max_str_digits'):
        pytest.skip('this Python has no limit on printing ints')
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(before)


@pytest.fixture()
def local_dg() -> DeepGym:
    """Return a DeepGym client in local mode."""
    return DeepGym(mode='local')


@pytest.fixture()
def registry_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temp registry cache, so registering an environment never touches ~/.deepgym."""
    folder = tmp_path / 'cache'
    folder.mkdir()
    monkeypatch.setattr('deepgym.registry._get_cache_dir', lambda: folder)
    return folder


@pytest.fixture()
def sorting_env() -> Environment:
    """Return the python_sorting example environment."""
    return Environment(
        task=(SORTING_DIR / 'task.md').read_text(encoding='utf-8'),
        verifier_path=SORTING_DIR / 'verifier.py',
        difficulty='easy',
        domain='coding',
        tags=['sorting'],
    )


@pytest.fixture()
def sorting_solution() -> str:
    """Return the reference solution for the python_sorting example."""
    return (SORTING_DIR / 'reference_solution.py').read_text(encoding='utf-8')


@pytest.fixture()
def two_sum_env() -> Environment:
    """Return the two_sum example environment."""
    return Environment(
        task=(TWO_SUM_DIR / 'task.md').read_text(encoding='utf-8'),
        verifier_path=TWO_SUM_DIR / 'verifier.py',
        difficulty='medium',
        domain='coding',
        tags=['arrays', 'hash-map'],
    )


@pytest.fixture()
def two_sum_solution() -> str:
    """Return the reference solution for the two_sum example."""
    return (TWO_SUM_DIR / 'reference_solution.py').read_text(encoding='utf-8')


@pytest.fixture()
def string_env() -> Environment:
    """Return the string_manipulation example environment."""
    return Environment(
        task=(STRING_DIR / 'task.md').read_text(encoding='utf-8'),
        verifier_path=STRING_DIR / 'verifier.py',
        difficulty='easy',
        domain='coding',
        tags=['strings'],
    )


@pytest.fixture()
def string_solution() -> str:
    """Return the reference solution for the string_manipulation example."""
    return (STRING_DIR / 'reference_solution.py').read_text(encoding='utf-8')


@pytest.fixture()
def sample_verifier_code() -> str:
    """Return a simple verifier body that checks for a 'solve' function."""
    return (
        'import importlib.util\n'
        'spec = importlib.util.spec_from_file_location("solution", solution_path)\n'
        'mod = importlib.util.module_from_spec(spec)\n'
        'spec.loader.exec_module(mod)\n'
        'if hasattr(mod, "solve") and mod.solve(2) == 4:\n'
        '    return 1.0\n'
        'return 0.0\n'
    )


@pytest.fixture()
def sample_solution_code() -> str:
    """Return a trivial solution that defines solve(x) -> x*2."""
    return 'def solve(x):\n    return x * 2\n'


# ---------------------------------------------------------------------------
# Fake sandbox for benchmark runners
# ---------------------------------------------------------------------------


class RunnerSandbox:
    """Fake provider for benchmark runners (SWE-bench Pro, Terminal-Bench, CyberGym, MiMo).

    Those runners refuse local mode, so tests reach them through the sandbox code
    path. Uploads land in a temp dir and the runner runs from there, under *python* as
    the image's ``python3``; only the tests' own fixture repos and patches ever run this
    way. Like a real provider, it runs the command with sh and returns stdout and stderr
    as one stream.
    """

    network_blocked = True
    lifetime_s = None

    def __init__(self, python: str = sys.executable) -> None:
        self.root = Path(tempfile.mkdtemp(prefix='deepgym_fake_sandbox_'))
        self.id = f'fake-{self.root.name}'
        self.python = python

    def _path(self, sandbox_path: str) -> Path:
        return self.root / sandbox_path.lstrip('/')

    def upload(self, content: bytes, path: str) -> None:
        self._path(path).parent.mkdir(parents=True, exist_ok=True)
        self._path(path).write_bytes(content)

    def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: int | None = None,
    ) -> ExecResult:
        assert 'python3 /home/user/' in command  # python3 <runner> <task> [patch] [archive]
        command = command.replace('/home/user/', f'{self.root}/home/user/')
        command = command.replace('python3 ', f'{shlex.quote(self.python)} ', 1)
        proc = subprocess.run(
            ['sh', '-c', command],
            env={**os.environ, 'TMPDIR': str(self.root)},  # What it leaves goes with the sandbox.
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return ExecResult(proc.returncode, proc.stdout + proc.stderr)

    def delete(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


@pytest.fixture
def app() -> Iterator[App]:
    """A running loopback HTTP app for API tool tests, stopped afterwards."""
    served = App()
    yield served
    served.close()


@pytest.fixture()
def keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fake provider keys, and traces written under the test's directory."""
    monkeypatch.setenv('ANTHROPIC_API_KEY', FAKE_KEY)
    monkeypatch.setenv('OPENAI_API_KEY', FAKE_KEY)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path / 'traces'))


@pytest.fixture()
def client(tmp_path: Path, keys: None) -> Iterator[TestClient]:
    """A console on a temp database, with the fake keys, allowed to run model output
    locally, as the job tests need. A test module that needs another console defines its
    own ``client``, which takes precedence."""
    with make_client(tmp_path, allow_local_exec=True) as test_client:
        yield test_client


@pytest.fixture()
def sandbox_dg(monkeypatch: pytest.MonkeyPatch) -> DeepGym:
    """A sandbox-mode client whose benchmark runners run in a RunnerSandbox."""
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    monkeypatch.setattr('deepgym.core.open_sandbox', lambda provider, image: RunnerSandbox())
    return DeepGym(mode='docker')
