"""The ways a CLI comes onto a person's PATH: which program a build starts for each, and which
package opens to its agent's commands."""

import json
import os
import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_path
from deepgym.factory.builder import build
from deepgym.factory.builder_path import cli_program, is_script_in_front
from deepgym.factory.builder_reads import readable_paths, unreadable_paths
from deepgym.factory.builder_sandbox import AgentName
from tests import test_builder
from tests.test_builder_commands import _launch
from tests.test_builder_reads import codex_profile
from tests.test_builder_reads_links import _cli_reads

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_PNPM = """#!/bin/sh
basedir=$(dirname "$(echo "$0" | sed -e 's,\\\\\\\\,/,g')")
{}"""
_PNPM_10 = _PNPM.format("""if [ -x "$basedir/node" ]; then
  exec "$basedir/node"  "$basedir/../real/codex.js" "$@"
else
  exec node  "$basedir/../real/codex.js" "$@"
fi
""")
_PNPM_10_BINARY = _PNPM.format('"$basedir/../real/claude.exe"   "$@"\nexit $?\n')
_PNPM_11 = _PNPM.format("""else
  exec node  "$basedir_abs"/'../real/codex.js' "$@"
fi
# cmd-shim-target={real}/codex.js
""")


def _file(path: Path, text: str = '') -> Path:
    """An executable file at *path* that holds *text*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


_SCRIPTS = {
    'pnpm 10': (_PNPM_10, 'codex.js'),
    'pnpm 10, a binary': (_PNPM_10_BINARY, 'claude.exe'),
    'pnpm 11': (_PNPM_11, 'codex.js'),
    'exec': ('#!/bin/sh\n# mine\nexport A=b\nexec "{real}/codex" --yolo "$@"\n\n', 'codex'),
    'Nix': ('#! /nix/bash -e\nexec -a "$0" "{real}/.codex-wrapped"  "$@" \n', '.codex-wrapped'),
    'exec of a link': ('#!/usr/bin/env bash\nexec {real}/link/codex "$@"\n', 'codex'),
    'node by name': ('#!/bin/sh\nexec node "{real}/codex.js" "$@"\n', None),
    'node by path': ('#!/bin/sh\nexec {real}/node "{real}/codex.js" "$@"\n', None),
    'no path': ('#!/bin/sh\nexec codex "$@"\n', None),
    'a variable': ('#!/bin/sh\nexec "$HOME/codex" "$@"\n', None),
    'no exec': ('#!/bin/sh\n{real}/codex "$@"\n', None),
    'exec is not last': ('#!/bin/sh\nexec {real}/codex "$@"\necho late\n', None),
    'no such program': ('#!/bin/sh\nexec {real}/missing/codex "$@"\n', None),
    'an open quote': ("#!/bin/sh\nexec '{real}/codex\n", None),
    'empty': ('#!/bin/sh\n', None),
}


@pytest.mark.parametrize(('script', 'program'), _SCRIPTS.values(), ids=_SCRIPTS)
def test_a_build_starts_the_program_behind_a_script_only_if_it_names_it(
    script: str, program: str | None, tmp_path: Path
) -> None:
    real = tmp_path.resolve() / 'real'
    for name in ('codex', '.codex-wrapped', 'claude.exe', 'node'):
        _file(real / name, '\x7fELF')
    _file(real / 'codex.js', '#!/usr/bin/env node\n')
    (real / 'link').mkdir()
    (real / 'link/codex').symlink_to(real / 'codex')
    in_front = _file(tmp_path.resolve() / 'bin/shim', script.replace('{real}', str(real)))
    link = tmp_path / 'link'
    link.symlink_to(in_front)

    name = 'claude' if program == 'claude.exe' else 'codex'
    assert cli_program(name, str(link)) == str(real / program if program else in_front)


@pytest.mark.parametrize(
    ('first_line', 'in_front'),
    [
        ('#!/usr/bin/env node', False),
        ('#!/usr/bin/env -S node --no-warnings', False),
        ('#!/usr/bin/node', False),
        ('\x7fELF', False),
        ('#!/usr/bin/env bash', True),
        ('#!/bin/sh', True),
    ],
)
def test_a_cli_in_javascript_is_no_script_in_front_of_one(
    first_line: str, in_front: bool, tmp_path: Path
) -> None:
    assert is_script_in_front(_file(tmp_path / 'codex', f'{first_line}\n')) is in_front


@pytest.mark.parametrize('scripts', [['a'], ['a', 'b']], ids=['itself', 'each other'])
def test_a_script_that_leads_back_to_itself_ends_the_search(
    scripts: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is returned itself, and the check before the session refuses it."""
    paths = [tmp_path.resolve() / name / 'codex' for name in scripts]
    for path, starts in zip(paths, paths[1:] + paths[:1], strict=True):
        _file(path, f'#!/bin/sh\nexec "{starts}" "$@"\n')
    behind, asked = builder_path._behind, []

    def counted(script: Path, name: str) -> Path | None:
        asked.append(script)
        assert len(asked) <= len(paths), 'the search does not end'
        return behind(script, name)

    monkeypatch.setattr(builder_path, '_behind', counted)
    assert cli_program('codex', str(paths[0])) == str(paths[0])


@pytest.mark.skipif(os.geteuid() == 0, reason='root may list every folder')
@pytest.mark.usefixtures('builds_dir')
@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_a_build_starts_in_a_home_folder_that_may_not_be_listed(
    agent: AgentName, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source, the workspace and the CLI are in it too."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    source = _file(home / 'source.py')
    home.chmod(0o311)
    try:
        assert _launch(agent, str(source), home, monkeypatch, headless=True)
    finally:
        home.chmod(0o755)


def test_a_build_starts_a_cli_by_its_real_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    """Homebrew and Codex's own installer put a link on PATH. On macOS Codex 0.180.0 starts
    itself again by the path it was started by, and its sandbox has no link. The installer's
    program is in ~/.codex: that folder is not denied as a whole, as Codex could not start."""
    codex = tmp_path.resolve() / '.codex'
    real = codex / 'packages/standalone/releases/1/bin/codex'
    note = "import json, sys; json.dump(sys.argv, open('started', 'w')); sys.exit(17)"
    _file(real, f'#!{sys.executable}\n{note}\n')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin/codex').symlink_to(real)
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path / 'bin'), os.environ['PATH']]))
    monkeypatch.setenv('OPENAI_API_KEY', 'not-a-real-key')
    source = _file(tmp_path / 'source.py')

    with pytest.raises(ValueError, match='exited with code 17'):
        build(str(source), 'codex', tmp_path / 'out', headless=True, mode='docker')

    argv = json.loads((tmp_path / 'out/started').read_text())
    denied = [path for path, rule in codex_profile(argv).items() if rule == {'.': 'deny'}]
    assert argv[0] == str(real)
    assert str(codex) not in denied and str(codex / 'auth.json') in denied


@pytest.mark.parametrize('place', ['inside', 'beside', 'linked'])
def test_the_package_with_codexs_program_for_this_system_opens_too(
    place: str, tmp_path: Path
) -> None:
    """npm install -g puts it inside the first package, a local npm, bun and yarn beside it, and
    pnpm a link to it. No other package opens, whatever the first one names, nor the project
    that a local npm installed them for."""
    project = tmp_path.resolve() / 'project'
    modules, other = project / 'node_modules', tmp_path.resolve() / 'store/node_modules'
    package = modules / '@openai/codex'
    names = ['@openai/codex-win32-x64', '@openai/codex-linux-x64', '..', '../..', '../src']
    _file(package / 'package.json', json.dumps({'optionalDependencies': dict.fromkeys(names, '1')}))
    for folder in (project, project / 'src', tmp_path):
        _file(folder / 'package.json', '{}')
    _file(package / 'bin/codex.js')
    _file(modules / '@openai/private/key.txt')
    holder = {'inside': package / 'node_modules', 'beside': modules, 'linked': other}[place]
    program = holder / '@openai/codex-linux-x64'
    _file(program / 'package.json', '{}')
    if place == 'linked':
        (modules / '@openai/codex-linux-x64').symlink_to(program)

    assert _cli_reads(package / 'bin/codex.js', tmp_path) == [package, program]


@pytest.mark.parametrize('text', ['', '[]', '{}', '{"optionalDependencies": 1}'])
def test_a_package_that_names_no_other_opens_alone(text: str, tmp_path: Path) -> None:
    package = tmp_path.resolve() / 'node_modules/codex'
    _file(package / 'package.json', text)
    assert _cli_reads(_file(package / 'bin/codex.js'), tmp_path) == [package]


def test_codex_from_homebrew_opens_the_folder_of_its_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never the home folder or one at its top, where a person may have unpacked it."""
    home = tmp_path.resolve() / 'home'
    monkeypatch.setenv('HOME', str(home))
    cask = tmp_path.resolve() / 'brew/Caskroom/codex/0.180.0'
    for folder, opens in ((cask, ''), (home, 'bin/codex'), (home / 'codex', 'bin/codex')):
        _file(folder / 'codex-package.json', '{}')
        assert _cli_reads(_file(folder / 'bin/codex'), tmp_path) == [folder / opens]


def test_codexs_own_installer_opens_nothing_else_of_codexs_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It puts Codex into ~/.codex, beside the login, the settings and every session. On Linux
    Codex opens nothing inside a denied folder, so each other entry is denied by its name."""
    monkeypatch.setenv('HOME', str(tmp_path))
    codex = tmp_path.resolve() / '.codex'
    package = codex / 'packages/standalone/releases/0.180.0-linux'
    _file(package / 'codex-package.json', '{}')
    cli = str(_file(package / 'bin/codex'))
    for name in ('config.toml', 'sessions/2026/rollout.jsonl', 'packages/standalone/install.lock'):
        _file(codex / name)
    (codex / 'projects').symlink_to(tmp_path)  # Denied, it would close the source as well.
    workspace, home = tmp_path / 'ws', tmp_path / 'b/home'

    readable = readable_paths(workspace, home, 'https://example.com/x.py', None, cli, {})
    closed = unreadable_paths(home, cli)

    assert [path for path in readable if path.is_relative_to(codex)] == [package]
    names = ['.credentials.json', 'auth.json', 'config.toml', 'sessions']  # No login is there yet.
    assert [path for path in closed if path.is_relative_to(codex)] == [codex / n for n in names]
    assert codex in unreadable_paths(home, os.devnull)  # The build of another CLI closes it whole.
