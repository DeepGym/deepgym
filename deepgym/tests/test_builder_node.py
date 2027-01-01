"""The Node of a person's machine in a build: what of it starts there, which files open for that,
and which stay closed. With the real CLIs: test_builder_programs_cli.py."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_path
from deepgym.factory.builder_path import SYSTEM, programs, search_path
from deepgym.factory.builder_reads import readable_paths
from tests.test_builder_commands import _launch
from tests.test_builder_installs import _file

pytestmark = pytest.mark.usefixtures('cli_host')

_NPM = {'npm': 'npm/bin/npm-cli.js', 'npx': 'npm/bin/npx-cli.js'}
_WITH_NODE = _NPM | {'corepack': 'corepack/dist/corepack.js'}
_MODULES = 'lib/node_modules'
_SCRIPT = '#!/usr/bin/env node\n'
# As nodejs.org's archives and nvm lay Node out, with another global package and npm's settings.
_OFFICIAL = {
    **{f'bin/{name}': f'-> ../{_MODULES}/{script}' for name, script in _WITH_NODE.items()},
    **{f'{_MODULES}/{script}': _SCRIPT for script in _WITH_NODE.values()},
    'bin/mine': f'-> ../{_MODULES}/mine/cli.js',
    f'{_MODULES}/mine/cli.js': _SCRIPT,
    'etc/npmrc': '',
}
_KEG = 'Cellar/node/26.7.0'
_HOMEBREW = {
    'bin/node': f'-> ../{_KEG}/bin/node',
    **{f'{_KEG}/bin/{name}': f'-> ../../../../{_MODULES}/{to}' for name, to in _NPM.items()},
    **{f'{_MODULES}/{script}': _SCRIPT for script in _NPM.values()},
    f'{_MODULES}/mine/cli.js': _SCRIPT,
}
_DEBIAN = {
    **{f'bin/{name}': f'-> ../share/nodejs/{script}' for name, script in _NPM.items()},
    **{f'share/nodejs/{script}': _SCRIPT for script in _NPM.values()},
}
_IN_MODULES = {name: f'{_MODULES}/{script}' for name, script in _WITH_NODE.items()}


def _host(root: Path, monkeypatch: pytest.MonkeyPatch, node: str, files: dict[str, str]) -> Path:
    """Put a stand-in for Node at *node* below *root*, which says where it is, and *files*, each a
    program with that text or ``-> `` a link. Their ``bin`` is first on PATH: return *root*."""
    root = root.resolve()
    _file(root / node, f'#!/bin/sh\necho {root / node}\n')
    for name, text in files.items():
        path = root / name
        if text.startswith('-> '):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(text.removeprefix('-> '))
        else:
            _file(path, text)
    monkeypatch.setenv('PATH', os.pathsep.join([str(root / 'bin'), *SYSTEM]))
    return root


@pytest.mark.parametrize(
    ('node', 'files', 'with_it', 'opened'),
    [
        ('bin/node', _OFFICIAL, _IN_MODULES, [f'{_MODULES}/npm', f'{_MODULES}/corepack']),
        (  # After a global install, npm's link is a script of mise's.
            'bin/node',
            _OFFICIAL | {'bin/npm': '#!/usr/bin/env bash\n'},
            _IN_MODULES,
            [f'{_MODULES}/npm', f'{_MODULES}/corepack'],
        ),
        (
            f'{_KEG}/bin/node',
            _HOMEBREW,
            {name: _IN_MODULES[name] for name in _NPM},
            [f'{_MODULES}/npm'],
        ),
        (
            'bin/node',
            _DEBIAN,
            {name: f'share/nodejs/{script}' for name, script in _NPM.items()},
            [f'share/nodejs/{script}' for script in _NPM.values()],
        ),
        ('bin/node-22', {'bin/node': '-> node-22'}, {}, []),
        (  # As volta's and mise's, which stand in for Node on PATH.
            'tools/node/24.24.0/bin/node',
            {'bin/node': '#!/bin/sh\nexec "$(dirname "$0")/../tools/node/24.24.0/bin/node" "$@"\n'}
            | {f'tools/node/24.24.0/{name}': text for name, text in _OFFICIAL.items()},
            {name: f'tools/node/24.24.0/{path}' for name, path in _IN_MODULES.items()},
            [f'tools/node/24.24.0/{_MODULES}/{name}' for name in ('npm', 'corepack')],
        ),
    ],
    ids=['nodejs.org and nvm', 'mise', 'Homebrew', 'Debian', 'alone', 'a version manager'],
)
def test_a_build_starts_node_and_what_came_with_it_and_opens_nothing_else_of_it(
    node: str,
    files: dict[str, str],
    with_it: dict[str, str],
    opened: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not another global package, npm's settings, nor a folder that holds them. On Linux the
    files of Debian's packages are in /usr, which is open."""
    root = _host(tmp_path / 'host', monkeypatch, node, files)

    found = programs(sys.executable)
    readable = readable_paths(
        tmp_path / 'ws', tmp_path / 'b/home', 'https://example.com/s.py', None, sys.executable, {}
    )

    assert {name: found[name] for name in found if name not in ('deepgym', 'git')} == {
        name: str(root / path) for name, path in {'node': node, **with_it}.items()
    }
    assert programs(str(_file(tmp_path / 'cli/codex.js', _SCRIPT))) == found
    below = [path for path in readable if path.is_relative_to(root) or root.is_relative_to(path)]
    assert below == [root / path for path in (_KEG if _KEG in node else node, *opened)]


@pytest.mark.parametrize(
    'says', [None, '', 'echo no version is set for node', 'exit 126', 'echo /bin/sh']
)
def test_what_does_not_say_where_node_is_counts_as_none(
    says: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a version manager without a Node of its own, or a machine without any (None). One that a
    script starts with a loader, as on an old Linux, says where the loader is."""
    if says is not None:
        _file(tmp_path / 'bin/node', f'#!/bin/sh\n{says}\n')
    monkeypatch.setenv('PATH', str(tmp_path / 'bin'))
    assert not programs(sys.executable).keys() & {'node', *_WITH_NODE}


def test_a_node_that_takes_too_long_to_say_where_it_is_counts_as_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a version manager's own that starts a download there."""
    _file(tmp_path / 'bin/node', '#!/bin/sh\nsleep 5\necho "$0"\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / 'bin'), *SYSTEM]))
    monkeypatch.setattr(builder_path, '_NODE_SAYS_WITHIN_S', 0.1)
    assert 'node' not in programs(sys.executable)


def test_a_node_is_asked_only_in_a_folder_with_a_whole_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One such as ./node_modules/.bin is another in each project."""
    root = _host(tmp_path / 'host', monkeypatch, 'bin/node', {})
    started = tmp_path / 'started'
    _file(tmp_path / 'project/node_modules/.bin/node', f'#!/bin/sh\ntouch {started}\necho "$0"\n')
    monkeypatch.chdir(tmp_path / 'project')
    monkeypatch.setenv('PATH', os.pathsep.join(['./node_modules/.bin', '', os.environ['PATH']]))
    assert programs(sys.executable)['node'] == str(root / 'bin/node')
    assert not started.exists()


def test_a_node_in_the_home_folder_itself_stops_only_a_cli_that_needs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build reads nothing of the home folder itself."""
    _file(tmp_path / 'node', f'#!/bin/sh\necho {tmp_path / "node"}\n')
    monkeypatch.setenv('PATH', str(tmp_path))
    assert 'node' not in programs(sys.executable)
    with pytest.raises(ValueError, match='node is on your PATH only in your home folder itself'):
        programs(str(_file(tmp_path / 'cli/codex.js', _SCRIPT)))


def test_node_is_asked_without_the_options_that_the_person_gives_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One could load a file that prints something first, or that is not there."""
    monkeypatch.setenv('NODE_OPTIONS', '--require ./mine.js')
    node = _file(tmp_path / '24/bin/node', '#!/bin/sh\necho "$NODE_OPTIONS$0"\n')
    (tmp_path / 'current').symlink_to('24')
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / 'current/bin'), *SYSTEM]))
    assert programs(sys.executable)['node'] == str(node.resolve())


@pytest.mark.parametrize(('own', 'told'), [(None, 'true'), ('false', 'false')])
@pytest.mark.parametrize('name', ['npm', 'npx'])
def test_npm_looks_for_no_registry_unless_a_command_says_so(
    name: str, own: str | None, told: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build reaches none. npm 11.21.3 did not end when Claude Code's sandbox refused each of
    its requests, and offline it says at once which package is not there. Offline too, it asks
    whether there is a newer npm, if that is not switched off."""
    told_to = 'echo "$1 $npm_config_offline $npm_config_update_notifier"'
    script = {f'{_MODULES}/{_NPM[name]}': f'#!/bin/sh\n{told_to}\n'}
    _host(tmp_path / 'host', monkeypatch, 'bin/node', script)
    monkeypatch.setenv('PATH', search_path(tmp_path / 'bin', sys.executable))
    monkeypatch.delenv('npm_config_offline', raising=False)
    if own:
        monkeypatch.setenv('npm_config_offline', own)
    done = subprocess.run([name, 'ci'], capture_output=True, text=True, check=True)
    assert done.stdout == f'ci {told} false\n'


@pytest.mark.parametrize('has_node', [True, False])
def test_a_workspace_gets_a_package_json_if_the_agent_gets_node(
    has_node: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Node looks for one in each folder above a script, and on macOS one that it may not read ends
    it, such as one that a person has in their home folder."""
    if has_node:
        _host(tmp_path / 'host', monkeypatch, 'bin/node', {})
    else:
        monkeypatch.setattr(builder_path, '_node', lambda path: {})
    (tmp_path / 'source.py').touch()
    _launch('claude', str(tmp_path / 'source.py'), tmp_path, monkeypatch, headless=True)
    assert (tmp_path / 'output/package.json').exists() == has_node
