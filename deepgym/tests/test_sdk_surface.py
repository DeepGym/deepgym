"""Every name DeepGym imports from an optional SDK still exists in the installed release.

The SDKs are imported lazily, inside the functions that use them, so a release that renames
or drops a name breaks only when that code runs. The names are read from the source, so the
list can't fall behind it. Imports under ``if TYPE_CHECKING:`` never run and are left out;
imports inside ``try`` are kept, since a fallback there hides the break instead of fixing
it. An SDK that isn't installed is skipped, unless ``DEEPGYM_REQUIRE_SDKS`` is set, as the
nightly newest-dependencies workflow does after installing them all.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import os
import re
import sys
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from deepgym.exceptions import SandboxError

SRC = Path(__file__).resolve().parents[1] / 'src' / 'deepgym'
# The packages behind DeepGym's optional extras (pyproject.toml).
OPTIONAL = frozenset(
    {
        'anthropic',
        'daytona',
        'datasets',
        'e2b',
        'e2b_dockerfile_utils',
        'e2b_desktop',
        'fastapi',
        'huggingface_hub',
        'lm_eval',
        'modal',
        'openai',
        'pyarrow',
        'uvicorn',
    }
)


def _type_only(tree: ast.Module) -> set[int]:
    """Ids of the nodes under ``if TYPE_CHECKING:``."""
    skipped: set[int] = set()
    for node in ast.walk(tree):
        test = getattr(node, 'test', None)
        name = getattr(test, 'id', None) or getattr(test, 'attr', None)
        if isinstance(node, ast.If) and name == 'TYPE_CHECKING':
            skipped |= {id(inner) for stmt in node.body for inner in ast.walk(stmt)}
    return skipped


def _imported() -> dict[str, set[str]]:
    """Module -> names DeepGym's source imports from it at run time, per optional SDK."""
    found: dict[str, set[str]] = {}
    for path in SRC.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        type_only = _type_only(tree)
        for node in ast.walk(tree):
            if id(node) in type_only:
                continue
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split('.')[0] in OPTIONAL:
                    names = {a.name for a in node.names if a.name != '*'}
                    found.setdefault(node.module, set()).update(names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] in OPTIONAL:
                        found.setdefault(alias.name, set())
    return found


IMPORTED = _imported()
_OURS, _ANOTHERS = (f'{0:08}-0000-0000-0000-{n:012}' for n in (1, 2))  # ids of builds


def _require(sdk: str) -> None:
    if importlib.util.find_spec(sdk) is None:
        assert not os.environ.get('DEEPGYM_REQUIRE_SDKS'), f'{sdk} is not installed'
        pytest.skip(f'{sdk} is not installed')


def _has(module: object, parent: str, name: str) -> bool:
    if hasattr(module, name):
        return True
    try:  # a submodule isn't an attribute until it is imported
        importlib.import_module(f'{parent}.{name}')
    except ImportError:
        return False
    return True


def test_the_scan_finds_the_sdk_imports() -> None:
    assert {'daytona', 'e2b', 'modal'} <= {module.split('.')[0] for module in IMPORTED}


def test_the_scan_covers_the_anthropic_client() -> None:
    """The one Anthropic name every client the library makes depends on."""
    assert 'Anthropic' in IMPORTED.get('anthropic', ())


@pytest.mark.parametrize('module', sorted(IMPORTED))
def test_the_installed_sdk_has_what_deepgym_imports(module: str) -> None:
    _require(module.split('.')[0])
    imported = importlib.import_module(module)

    missing = sorted(name for name in IMPORTED[module] if not _has(imported, module, name))

    assert not missing, f'{module} no longer has {missing}'


def _parameters(function: object) -> set[str]:
    """Return *function*'s parameter names, with the keys of the TypedDict that its ``**opts`` are
    declared as, without evaluating its annotations: Python 3.14 evaluates them for a signature,
    and modal 1.7.0's raise a TypeError there."""
    if sys.version_info >= (3, 14):
        import annotationlib

        unevaluated = annotationlib.Format.STRING
        parameters = inspect.signature(function, annotation_format=unevaluated).parameters
    else:
        parameters = inspect.signature(function).parameters
    names = set(parameters)
    for parameter in parameters.values():
        # Unpack[Options], or *<class 'Options'> as Python 3.11 writes one that it evaluated.
        written = r"(?:Unpack\[|\*<class ')(?:[\w.]+\.)?(\w+)"
        declared = re.search(written, str(parameter.annotation))
        if parameter.kind is parameter.VAR_KEYWORD and declared:
            options = getattr(sys.modules[function.__module__], declared[1])
            names |= options.__required_keys__ | options.__optional_keys__
    return names


@pytest.mark.parametrize('provider', ['e2b', 'modal'])
def test_the_installed_sdk_takes_the_network_options_deepgym_passes(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """These options are all that keeps a sandbox offline, and the scan above can't see them."""
    _require(provider)
    sdk = importlib.import_module(provider)
    accepted = _parameters(sdk.Sandbox.create)
    passed: set[str] = set()

    def create(*args: object, **options: object) -> SimpleNamespace:
        passed.update(options)
        # A provider class may run a command as its sandbox boots: E2B's starts in the
        # background, then is waited for.
        ran = SimpleNamespace(exit_code=0, stdout='', stderr='')
        started = SimpleNamespace(pid=1, wait=lambda **heard: ran)
        commands = SimpleNamespace(run=lambda *_, **__: started)
        return SimpleNamespace(sandbox_id='id', object_id='id', commands=commands)

    monkeypatch.setattr(sdk.Sandbox, 'create', create)
    if provider == 'modal':
        monkeypatch.setattr(sdk.App, 'lookup', lambda *args, **kwargs: None)
    monkeypatch.delitem(sys.modules, f'deepgym.sandboxes.{provider}.sandbox', raising=False)
    module = importlib.import_module(f'deepgym.sandboxes.{provider}.sandbox')
    cls = module.E2BSandbox if provider == 'e2b' else module.ModalSandbox
    if provider == 'e2b':  # or Python's end would ask E2B what this process left there
        monkeypatch.setattr(module.leftovers, '_asked', {})

    cls()
    # modal 1.6, the newest that installs on Python 3.10, has no allowlist to pass.
    if provider == 'e2b' or hasattr(sdk, 'OutboundRoute'):
        cls(egress=('api.example.com',))

    assert passed and passed <= accepted, f'{provider} no longer takes {sorted(passed - accepted)}'


class _BuildApi(BaseHTTPRequestHandler):
    """E2B's answers about a template without a build, whose first one, OURS, ends at once. The
    server's *builds* are then all of its builds, newest first, with the state of each. With a *log*
    the build fails once it has written that, else before it starts."""

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers['Content-Length']))
        if self.path != '/v3/templates':  # the start of the build
            if self.server.log:
                return self._answer(202, None)
            return self._answer(400, {'code': 400, 'message': 'the build is over'})
        self.server.asked = True
        nothing = {'public': False, 'names': [], 'tags': [], 'aliases': []}
        self._answer(202, {'templateID': 'one', 'buildID': _OURS, **nothing})

    def do_GET(self) -> None:
        if not self.server.asked:
            return self._answer(404, {'code': 404, 'message': 'no such template'})
        if '/aliases/' in self.path:  # is there one?
            return self._answer(200, {'templateID': 'one', 'public': False})
        asked = parse_qs(urlsplit(self.path).query)
        if '/status' in self.path:
            begin = int(asked.get('logsOffset', ['0'])[0])
            part = self.server.log[begin : begin + 100]
            line = {'timestamp': '2026-01-01T00:00:00Z', 'level': 'info'}
            ended = {'status': 'error', 'reason': {'message': 'the build is over'}, 'logs': []}
            entries = [{**line, 'message': message} for message in part]
            one = {'templateID': 'one', 'buildID': _OURS}
            return self._answer(200, {**one, **ended, 'logEntries': entries})
        states = asked.get('statuses', ['ready,building,waiting,error'])[0].split(',')
        now = '2026-01-01T00:00:00Z'
        more = {'cpuCount': 2, 'memoryMB': 512, 'tags': [], 'createdAt': now, 'updatedAt': now}
        found = [
            {'buildID': build, 'status': state, **more}
            for build, state in self.server.builds
            if state in states
        ]
        self._answer(200, found[: int(asked.get('limit', ['100'])[0])])

    def _answer(self, status: int, said: object) -> None:
        body = json.dumps(said).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def build_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[ThreadingHTTPServer]:
    _require('e2b')
    with ThreadingHTTPServer(('127.0.0.1', 0), _BuildApi) as server:
        server.asked, server.builds, server.log = False, [], []
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv('E2B_API_URL', f'http://127.0.0.1:{server.server_port}')
        monkeypatch.setenv('E2B_API_KEY', f'e2b_{0:040}')
        yield server
        server.shutdown()


@pytest.mark.parametrize(
    'builds',
    [
        [(_OURS, 'error')],
        [(_ANOTHERS, 'error'), (_OURS, 'error')],
        [(_OURS, 'error'), (_ANOTHERS, 'waiting')],
    ],
    ids=['ours', 'a newer one', 'an older one'],
)
def test_the_installed_e2b_sdk_tells_our_build_from_anothers(
    build_api: ThreadingHTTPServer, builds: list[tuple[str, str]]
) -> None:
    """It names a build of its own only in a line that it logs."""
    from e2b import Template

    if not hasattr(Template, 'list_builds'):
        pytest.skip('e2b before 2.65, as on Python 3.10, cannot tell')
    from deepgym.sandboxes import SandboxResources
    from deepgym.sandboxes.e2b.images import _build_now

    build_api.builds = builds
    template, size = Template().from_image('debian'), SandboxResources()
    ours, has_place = len(builds) == 1, threading.Event()
    with pytest.raises(SandboxError, match='the build is over') if ours else nullcontext():
        ended = _build_now(template, 'one', size, size, '', 'debian', has_place.set, last=True)
        assert 'the build is over' in str(ended)
    assert has_place.is_set()


def test_the_installed_e2b_sdk_gives_a_log_again(build_api: ThreadingHTTPServer) -> None:
    """In parts of 100 lines, if it is asked with the ids that it logs of a build."""
    from e2b import BuildException, Template

    from deepgym.sandboxes.e2b.builds import read_again

    build_api.log = [f'line {number}' for number in range(250)]
    logs = []
    with pytest.raises(BuildException, match='the build is over'):
        Template.build(
            Template().from_image('debian'),
            'one',
            on_build_logs=lambda entry: logs.append(entry.message),
        )
    ids = next(line for line in logs if _OURS in line)
    assert 'line 249' in logs
    logs.remove('line 7')
    assert read_again(logs) == [*logs[: logs.index(ids) + 1], *build_api.log]
