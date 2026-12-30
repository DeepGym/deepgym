"""The file that installs the CLIs where an image's Node is too old for npm to do it, run against a
registry on this machine that has packages of the same form as the real ones."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest

from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.image_python import source_of

CLAUDE, CODEX = SUPPORTED_CLIS['anthropic'], SUPPORTED_CLIS['openai']
CLIS = [text for cli in (CLAUDE, CODEX) for text in (cli.command, cli.package, cli.version)]
CODEX_HOME = f'lib/node_modules/{CODEX.package}'
PROGRAM = f'{CODEX_HOME}/node_modules/{CODEX.package}-linux-x64/vendor/x86_64/bin/codex'


def _about(cli: object, starts: str, linux: str, **more: object) -> str:
    """The package.json of *cli*, whose command starts the file *starts*. *linux* is its package for
    Linux on x86-64, and there are others."""
    platforms = {f'{cli.package}-{name}': linux for name in ('linux-x64', 'linux-x64-musl')}
    about = {'bin': {cli.command: starts}, 'optionalDependencies': platforms}
    return json.dumps(about | more)


# Every package of the registry by name and version, with its files.
PACKAGES = {
    (CLAUDE.package, CLAUDE.version): {
        'package.json': _about(
            CLAUDE, 'bin/claude.exe', CLAUDE.version, scripts={'postinstall': 'node install.cjs'}
        ),
        'bin/claude.exe': 'the script did not run',
    },
    (f'{CLAUDE.package}-linux-x64', CLAUDE.version): {'claude': '#!/bin/sh\necho claude "$@"\n'},
    (CODEX.package, CODEX.version): {
        'package.json': _about(
            CODEX, 'bin/codex.js', f'npm:{CODEX.package}@{CODEX.version}-linux-x64'
        ),
        'bin/codex.js': '#!/usr/bin/env node\n',
    },
    (CODEX.package, f'{CODEX.version}-linux-x64'): {
        'vendor/x86_64/bin/codex': '#!/bin/sh\necho codex "$@"\n',
        'vendor/x86_64/path/rg': '#!/bin/sh\n',
    },
}


def _archive(files: dict[str, str]) -> bytes:
    """*files* as npm packs them, though of another account and open to its group. The same bytes
    each time: the registry gives the checksum in one answer and the archive in another."""
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode='w') as archive:
        for name, text in files.items():
            member = tarfile.TarInfo(f'package/{name}')
            member.size, member.uid, member.gid = len(text), 1000, 1000
            member.mode = 0o775 if text.startswith('#!/bin/sh') else 0o664
            archive.addfile(member, io.BytesIO(text.encode()))
    return gzip.compress(blob.getvalue(), mtime=0)


class _Registry(ThreadingHTTPServer):
    """Answers as npm's registry does, below /npm. *fault* is what is wrong with its first *bad*
    answers to each address."""

    fault = ''
    bad = 3

    def __init__(self) -> None:
        super().__init__(('127.0.0.1', 0), _Answer)
        self.asked: list[str] = []
        self.address = f'http://127.0.0.1:{self.server_port}/npm'


class _Answer(BaseHTTPRequestHandler):
    server: _Registry

    def log_message(self, *_: object) -> None: ...

    def do_GET(self) -> None:
        (package, _, version), asked = self.path[5:].partition('/-/'), self.server.asked
        asked.append(self.path)
        fault = self.server.fault if asked.count(self.path) <= self.server.bad else ''
        if fault == 'no answer':
            return None
        statuses = {'a login': 401, 'too many': 429, 'a fault': 500, 'overloaded': 503}
        if status := statuses.get(fault):
            return self.send_error(status)
        if not version and '/' in package:  # some registries want the name as npm writes it
            return self.send_error(404)
        package, whole = unquote(package), fault != 'breaks off'
        if version:
            return self._send(_archive(PACKAGES[package, version]), whole=whole)
        versions = {
            version: {
                'dist': {
                    'tarball': f'{self.server.address}/{package}/-/{version}',
                    'integrity': _integrity(files if fault != 'wrong sum' else {'other': ''}),
                }
            }
            for (name, version), files in PACKAGES.items()
            if name == package
        }
        self._send(json.dumps({'versions': versions}).encode(), whole=whole)

    def _send(self, body: bytes, *, whole: bool) -> None:
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body if whole else body[:-20])


def _integrity(files: dict[str, str]) -> str:
    return 'sha512-' + base64.b64encode(hashlib.sha512(_archive(files)).digest()).decode()


@pytest.fixture
def registry() -> Iterator[_Registry]:
    with _Registry() as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


def _install(registry: str, prefix: Path, *clis: str) -> subprocess.CompletedProcess[str]:
    """Run the file as the build of an image does, with *prefix* as its /usr/local, and with a umask
    that some images set. Instead of a pause it prints how long that is."""
    (prefix / 'bin').mkdir(exist_ok=True)
    source = source_of('sandboxes/cli_unpack.py')
    waits = ('time.sleep(pause)', "print('waits', pause)")
    for text, here in (("'/usr/local'", repr(str(prefix))), waits):
        assert source.count(text) == 1
        source = source.replace(text, here)
    command = [sys.executable, '-I', '-c', source, registry, *(clis or CLIS)]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, umask=0o077)


@pytest.mark.parametrize('slash', ['', '/'])
def test_each_cli_lies_where_npm_puts_it(registry: _Registry, tmp_path: Path, slash: str) -> None:
    done = _install(registry.address + slash, tmp_path)

    assert (done.returncode, done.stderr) == (0, '')
    assert done.stdout.splitlines() == ['claude --version', 'codex --version']
    claude, codex = tmp_path / 'bin/claude', tmp_path / 'bin/codex'
    assert os.readlink(claude) == f'../lib/node_modules/{CLAUDE.package}/bin/claude.exe'
    assert os.readlink(codex) == f'../{CODEX_HOME}/bin/codex.js'
    assert subprocess.run([claude, '-p'], capture_output=True, text=True).stdout == 'claude -p\n'
    # A session refuses a program that others than root can change.
    modes = {stat.S_IMODE(file.stat().st_mode) for file in (claude, codex, tmp_path / PROGRAM)}
    assert modes == {0o755}
    assert (tmp_path / PROGRAM).parents[1].joinpath('path/rg').is_file()
    assert sum('/-/' in address for address in registry.asked) == len(PACKAGES)


def test_an_older_version_is_replaced_and_another_program_is_not(
    registry: _Registry, tmp_path: Path
) -> None:
    home = tmp_path / f'lib/node_modules/{CLAUDE.package}'
    claude, codex = (tmp_path / 'bin' / cli.command for cli in (CLAUDE, CODEX))
    beside = home.with_name('another-package')
    for folder in (home / 'bin', claude.parent, beside):
        folder.mkdir(parents=True)
    for old in (home / 'bin/claude.exe', home / 'cli.js', tmp_path / 'codex'):
        old.write_text('here before')
    claude.symlink_to(f'../lib/node_modules/{CLAUDE.package}/bin/claude.exe')
    codex.symlink_to('../codex')

    done = _install(registry.address, tmp_path)

    assert done.stdout == 'claude --version\n' and not (home / 'cli.js').exists()
    assert beside.is_dir()
    assert subprocess.run([claude, '-p'], capture_output=True, text=True).stdout == 'claude -p\n'
    assert done.returncode == 1 and 'File exists' in done.stderr and str(codex) in done.stderr
    assert codex.read_text() == 'here before'


@pytest.mark.parametrize('fault', ['no answer', 'too many', 'a fault', 'overloaded', 'breaks off'])
def test_a_download_that_fails_is_tried_again(
    registry: _Registry, tmp_path: Path, fault: str
) -> None:
    registry.fault, registry.bad = fault, 1
    done = _install(registry.address, tmp_path)
    assert (done.returncode, done.stderr) == (0, '') and 'waits 10\n' in done.stdout


@pytest.mark.parametrize(
    ('fault', 'why', 'tries'),
    [
        ('wrong sum', 'what came has another checksum', 3),
        ('breaks off', 'more expected', 3),
        ('a login', 'HTTP Error 401', 1),
    ],
)
def test_a_package_that_does_not_come_whole_is_not_there(
    registry: _Registry, tmp_path: Path, fault: str, why: str, tries: int
) -> None:
    registry.fault = fault
    done = _install(registry.address, tmp_path)
    assert done.returncode == 1 and why in done.stderr
    assert registry.asked.count(registry.asked[-1]) == tries
    assert done.stdout.splitlines() == ['waits 10', 'waits 60'][: tries - 1]
    assert f'{CLAUDE.package} {CLAUDE.version}' in done.stderr and 'Node 16' in done.stderr
    assert [*tmp_path.rglob('*')] == [tmp_path / 'bin']


def test_a_version_that_the_registry_lacks_ends_it(registry: _Registry, tmp_path: Path) -> None:
    done = _install(registry.address, tmp_path, CODEX.command, CODEX.package, '0.0.1')
    assert done.returncode == 1 and 'this version is not there' in done.stderr


def test_a_program_that_the_image_cannot_run_ends_it(
    registry: _Registry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linux = (f'{CLAUDE.package}-linux-x64', CLAUDE.version)
    monkeypatch.setitem(PACKAGES, linux, {'claude': '#!/bin/sh\necho no GLIBC_2.38 >&2; exit 1\n'})
    done = _install(registry.address, tmp_path)
    assert done.returncode == 1 and done.stderr.startswith('no GLIBC_2.38\n')
