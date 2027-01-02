"""The CLI supervisor runs the CLI from a copy of its program that only root can read, so the
CLI's own tools, which run as the agent's user too, cannot get into the CLI's process: read
its memory or environment, attach to it, or write through the files it holds open, its
output among them. tests/test_cli_protect_linux.py runs the real supervisor as root on Linux."""

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import _cli_protect, _cli_worker, cli_runtime
from deepgym.sandboxes import sealed_path
from deepgym.session import SandboxBackend
from tests.test_cli_relay_supervisor import _supervise as _supervise_stood_in
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

_ELF = b'\x7fELF' + bytes(60)
# sealed_path.py as the supervisor loads it, for a test that runs as no root: every file
# counts as root's own, but for those in a folder named `writable`.
_SEALED_STAND_IN = """
import os
class UnsealedError(Exception):
    pass
def resolve(path):
    real = os.path.realpath(path)
    if 'writable' in real.split('/'):
        raise UnsealedError(real)
    return real if os.path.exists(real) else None
def check(folders):
    for folder in folders:
        for name in os.listdir(resolve(folder)):
            resolve(os.path.join(folder, name))
"""
# The platform the tests that run as no root stand in for (the others run on this machine's).
_PACKAGE, _TARGET = _cli_protect._CODEX_PLATFORMS['x86_64']
_ENV = Path(os.path.realpath('/usr/bin/env'))  # what the start's own copy is made from
_START = ['setpriv', '/usr/bin/env', '--chdir=/work']  # how the session's command line ends


def _file(path: Path, data: bytes = _ELF) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0o755)
    return path


def _protected(monkeypatch, root, command, provider='anthropic', machine='x86_64', **changes):
    """What protect() makes of *command*, with PATH root/writable, then a relative entry, then
    root/bin, and the kernel keeping such a process from its user (or *changes* to the
    request, ``dumpable`` among them): the command line and its start, the CLI's environment,
    and the programs it would copy and the helpers it would link."""
    (root / 'run').mkdir()
    (root / 'run/sealed_path.py').write_text(_SEALED_STAND_IN)
    (root / 'opt').mkdir(exist_ok=True)
    (root / 'suid_dumpable').write_text(f'{changes.pop("dumpable", 2)}\n')
    monkeypatch.setattr(_cli_protect, '_SUID_DUMPABLE', root / 'suid_dumpable')
    mirrored = {}

    def mirror(folder: Path, home: str, programs: dict, helpers: list[Path]) -> Path:
        mirrored.update(programs=programs, helpers=sorted(helpers))
        return folder / home

    monkeypatch.setattr(_cli_protect, '_mirrored', mirror)
    monkeypatch.setattr(_cli_protect.os, 'uname', lambda: SimpleNamespace(machine=machine))
    config = {'argv': [command, '--', 'task'], 'provider': provider, 'prefix': [*_START],
              'env': {'PATH': f'{root}/writable:relative:{root}/bin'},
              'program_dir': f'{root}/opt/copies', **changes}  # fmt: skip
    _cli_protect.protect(config, root / 'run')
    copies = f'{root}/opt/copies/'
    return {
        'argv': [config['argv'][0].removeprefix(copies), *config['argv'][1:]],
        'start': [part.removeprefix(copies) for part in config['prefix']],
        'command': config['command'],
        'env': config['env'],
        **mirrored,
    }


def _codex(root: Path, where: str = 'nested') -> tuple[Path, Path]:
    """Codex's npm layout under *root*: its package and its platform package's target folder."""
    package = root / 'lib/node_modules/@openai/codex'
    launcher = _file(package / 'bin/codex.js', b'#!/usr/bin/env node\n')
    (root / 'bin').mkdir()
    (root / 'bin/codex').symlink_to(launcher)
    home = {'nested': package / 'node_modules' / _PACKAGE, 'in-the-launcher': package}.get(
        where, package.parents[1] / _PACKAGE
    )
    if where != 'in-the-launcher':  # the launcher's own vendor folder is its last resort
        _file(home / 'package.json', b'{}')
    return package, home / 'vendor' / _TARGET


def test_a_binary_cli_runs_from_a_copy_of_it(monkeypatch, tmp_path: Path) -> None:
    binary = _file(tmp_path / 'lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe')
    _file(binary.with_name('README.md'), b'not copied')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin/claude').symlink_to(binary)
    _file(tmp_path / 'writable/claude')  # first on PATH, in a folder the agent can change
    seen = _protected(monkeypatch, tmp_path, 'claude')
    assert (seen['argv'], seen['command']) == (['bin/claude.exe', '--', 'task'], 'claude')
    # The start runs its own copy too, from the drop to the agent's user to the CLI.
    assert seen['start'] == ['setpriv', 'bin/env', '--chdir=/work']
    assert seen['programs'] == {'claude.exe': binary.resolve(), 'env': _ENV}
    assert (seen['helpers'], list(seen['env'])) == ([], ['PATH'])


@pytest.mark.parametrize('where', ['nested', 'beside', 'in-the-launcher'])
def test_codex_runs_from_a_copy_of_its_platform_binary(monkeypatch, tmp_path, where) -> None:
    package, target = _codex(tmp_path, where)
    programs = [_file(target / 'bin/codex'), _file(target / 'bin/codex-code-mode-host')]
    helpers = [_file(target / 'codex-path/rg').parent, _file(target / 'codex-package.json')]
    seen = _protected(monkeypatch, tmp_path, 'codex', 'openai')
    assert (seen['argv'], seen['start'][1]) == (['bin/codex', '--', 'task'], 'bin/env')
    assert seen['programs'] == {**{path.name: path.resolve() for path in programs}, 'env': _ENV}
    assert seen['helpers'] == sorted(path.resolve() for path in helpers)
    # As the launcher sets them, for Codex and the commands it runs.
    assert seen['env']['CODEX_MANAGED_BY_NPM'] == '1'
    assert seen['env']['CODEX_MANAGED_PACKAGE_ROOT'] == str(package.resolve())


@pytest.mark.parametrize(
    ('layout', 'provider', 'why'),
    [
        ('none', 'anthropic', 'is in no PATH folder only root owns'),
        ('writable-only', 'anthropic', 'is in no PATH folder only root owns'),
        ('relative-only', 'anthropic', 'is in no PATH folder only root owns'),  # the work folder
        ('script', 'anthropic', 'is not a program'),
        ('script', 'openai', 'is not an absolute path that exists'),  # no platform binary
        ('copies-in-a-writable-folder', 'anthropic', 'writable'),
        ('another-machine', 'openai', 'riscv64'),
    ],
)
def test_a_cli_with_no_program_to_copy_is_refused(monkeypatch, tmp_path, layout, provider, why):
    command, machine = 'claude', 'x86_64'
    if layout == 'writable-only':
        _file(tmp_path / 'writable/claude')
    elif layout == 'relative-only':  # the supervisor runs in the agent's work folder
        monkeypatch.chdir(tmp_path)
        _file(tmp_path / 'relative/claude')
    elif layout == 'script':
        _file(tmp_path / 'bin/claude', b'#!/bin/sh\n')
    elif layout == 'copies-in-a-writable-folder':
        _file(tmp_path / 'bin/claude')
        (tmp_path / 'writable').mkdir()
        (tmp_path / 'opt').symlink_to(tmp_path / 'writable', target_is_directory=True)
    elif layout == 'another-machine':
        command, machine = 'codex', 'riscv64'
        _codex(tmp_path)
    with pytest.raises(RuntimeError, match=f'^Could not protect the CLI: .*{why}'):
        _protected(monkeypatch, tmp_path, command, provider, machine)


def test_a_cli_that_runs_as_root_keeps_its_rights(monkeypatch, tmp_path: Path) -> None:
    _file(tmp_path / 'bin/claude')
    start = ['/usr/bin/setpriv', '--reuid=0', '--', '/usr/bin/env', '--chdir=/work']
    made = _protected(monkeypatch, tmp_path, 'claude', prefix=[*start])
    assert made['start'] == [*start[:3], 'bin/env', start[4]]


_FAILS_CLOSED = {  # a CLI that is fine, but not what the kernel or the request says, and why
    'a-kernel-that-lets-the-user-in': ({'dumpable': 1}, 'fs.suid_dumpable is 1, not 0 or 2'),
    'a-kernel-saying-nothing': ({'dumpable': ''}, 'fs.suid_dumpable is , not 0 or 2'),
    'a-start-with-no-env': ({'prefix': ['setpriv']}, 'not in list'),
    'a-nul-in-path': ({'env': {'PATH': '/usr/bin:/a\0b'}}, 'null'),  # no bare ValueError
}


@pytest.mark.parametrize(('changes', 'why'), _FAILS_CLOSED.values(), ids=_FAILS_CLOSED)
def test_anything_unexpected_refuses_the_cli(monkeypatch, tmp_path, changes, why) -> None:
    _file(tmp_path / 'bin/claude')
    with pytest.raises(RuntimeError, match=f'^Could not protect the CLI: .*{why}'):
        _protected(monkeypatch, tmp_path, 'claude', **changes)


def test_a_check_that_is_not_there_refuses_the_cli(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match='^Could not protect the CLI: .*sealed_path.py'):
        _cli_protect.protect({}, tmp_path)  # no sealed_path.py staged beside it


@pytest.mark.parametrize(
    'helper',
    ['writable', 'writable-inside', 'file-inside', 'folder-link', 'file-link', 'unlistable'],
)
def test_codex_with_a_helper_others_can_change_is_refused(monkeypatch, tmp_path, helper) -> None:
    _, target = _codex(tmp_path)
    _file(target / 'bin/codex')
    if helper == 'writable':  # the agent could swap the whole helper folder
        _file(target / 'writable/rg')
    elif helper == 'writable-inside':  # or a folder deep in it
        _file(target / 'codex-resources/voice/writable/libx.so')
    elif helper == 'file-inside':  # or a file, in folders only root can change
        _file(target / 'codex-resources/voice/writable')
    elif helper == 'folder-link':  # a link to a folder, whose files the walk would not see
        (target / 'codex-resources').mkdir()
        (target / 'codex-resources/voice').symlink_to(tmp_path, target_is_directory=True)
    elif helper == 'file-link':  # a helper that is a link to a file the agent can change
        (target / 'codex-package.json').symlink_to(_file(tmp_path / 'writable/package.json'))
    elif os.geteuid() == 0:
        pytest.skip('root lists any folder')
    else:  # a folder the walk cannot list, which it would skip unchecked
        (target / 'codex-resources/voice').mkdir(parents=True)
        (target / 'codex-resources/voice').chmod(0o300)
    try:
        with pytest.raises(RuntimeError, match='^Could not protect the CLI: '):
            _protected(monkeypatch, tmp_path, 'codex', 'openai')
    finally:  # so the test's own folder can be removed, however the test ends
        if helper == 'unlistable':
            (target / 'codex-resources/voice').chmod(0o700)


@pytest.mark.parametrize('program', ['a-link', 'not-root-s'])
def test_only_a_file_root_owns_is_copied(tmp_path: Path, program: str) -> None:
    source = _file(tmp_path / 'pkg/bin/claude')
    if program == 'a-link':  # opened as checked: the kernel refuses to follow it
        source = tmp_path / 'pkg/bin/link'
        source.symlink_to(tmp_path / 'pkg/bin/claude')
    elif os.geteuid() == 0:
        pytest.skip('root owns what it makes')
    with pytest.raises(OSError) as refused:
        _cli_protect._mirrored(tmp_path / 'copies', 'bin', {'claude': source}, [])
    assert (refused.value.errno == errno.ELOOP) is (program == 'a-link')


@pytest.mark.parametrize('asked', [True, False], ids=['asked', 'a-wrapper'])
def test_the_supervisor_protects_the_cli_before_it_starts_it(monkeypatch, tmp_path, asked):
    (tmp_path / '_cli_protect.py').write_text(
        "def protect(config, directory):\n    config['argv'][0] = '/copies/claude'\n"
    )
    config = {'argv': ['claude'], 'env': {}, 'protect': asked}
    seen = _supervise_stood_in(monkeypatch, tmp_path, config)
    assert seen['started'][-1][-1] == ('/copies/claude' if asked else 'claude')


def test_a_part_that_does_not_load_ends_the_supervisor_before_it_starts(tmp_path: Path) -> None:
    (tmp_path / '_cli_protect.py').write_text('import gone')
    (tmp_path / 'request.json').write_text('{"protect": true}')
    with pytest.raises(ModuleNotFoundError):  # the host then knows that no CLI has run
        _cli_worker._supervise(tmp_path)
    assert not (tmp_path / 'status.json').exists()


def test_a_cli_the_supervisor_cannot_protect_does_not_start(monkeypatch, tmp_path) -> None:
    (tmp_path / '_cli_protect.py').write_text(
        "def protect(config, directory):\n    raise RuntimeError('Could not protect the CLI: x')\n"
    )
    seen = _supervise_stood_in(monkeypatch, tmp_path, {'argv': ['claude'], 'env': {}, 'protect': 1})
    assert seen['status']['error'] == 'Could not protect the CLI: x'
    assert seen['started'] == []  # not even the bridge
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('copy_s', [0, 11], ids=['a-quick-copy', 'a-slow-copy'])
def test_the_bridge_gets_its_own_time_after_the_copy(monkeypatch, tmp_path, copy_s) -> None:
    # Copying the CLI can take seconds: the bridge's 10 s to listen count from its own launch.
    (tmp_path / '_cli_protect.py').write_text(
        f'import time\ndef protect(config, directory):\n    time.sleep({copy_s})\n'
    )
    config = {'argv': ['claude'], 'env': {}, 'protect': True, 'timeout': 3600}
    seen = _supervise_stood_in(monkeypatch, tmp_path, config, clock=[1000.0])
    assert 'error' not in seen['status']
    assert seen['started'][-1][-1] == 'claude'  # the CLI ran


@pytest.mark.parametrize(
    ('command', 'protected'), [('claude', True), ('/usr/local/bin/claude', True), ('bash', False)]
)
def test_only_a_command_line_that_starts_the_cli_is_protected(monkeypatch, command, protected):
    box = FakeSandbox(False, [_USERS])
    uploads = {}
    monkeypatch.setattr(box, 'upload', lambda content, path: uploads.update({path: content}))
    ended = {'data': '', 'status': {'exit_code': 0, 'stop_reason': None}, 'started': True}
    monkeypatch.setattr(cli_runtime, '_poll', lambda *args: ended)
    SandboxBackend(box).run_cli(request(argv=(command, '-p', 'task')), lambda event: None)
    staged = {Path(path).name: content for path, content in uploads.items()}
    config = json.loads(staged['request.json'])
    assert config['protect'] is protected
    run = next(Path(p).parent.name for p in uploads if p.endswith('request.json'))[4:]
    assert config['program_dir'] == f'/opt/deepgym-cli-{run}'
    loaded = {'_cli_protect.py': _cli_protect.__file__, 'sealed_path.py': sealed_path.__file__}
    assert {name: staged.get(name) for name in loaded} == {
        name: Path(source).read_bytes() if protected else None for name, source in loaded.items()
    }
    removed = f'rm -rf -- /opt/deepgym-staging/cli-{run} /opt/deepgym-cli-{run}'
    assert any(removed in command for command in box.commands)
