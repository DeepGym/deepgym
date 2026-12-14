"""The options a Codex build passes with -c: TOML that Codex reads, and a profile that keeps
the agent's commands off every build's login copy, also when a folder on its path has a glob
character in its name."""

import re
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from deepgym.factory.builder_reads import unreadable_paths
from deepgym.factory.builder_sandbox import sandbox_args
from tests import test_builder
from tests.test_builder_reads import _REMOTE, _denied

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
_GLOB = re.compile(r'[\[\]*?]')
_TOKEN = re.compile(r'\*\*|\*|\?|\[\]?[^\]]*\]')
_REGEX = {'**': '.*', '*': '[^/]*', '?': '[^/]'}


def _options(home: Path, tmp_path: Path) -> list[str]:
    """Each value a headless Codex build with *home* passes after -c."""
    source = str(tmp_path / 'source')
    workspace = tmp_path / 'ws'
    workspace.mkdir(exist_ok=True)
    unreadable = unreadable_paths(workspace, home, source, None, sys.executable, {})
    args = sandbox_args('codex', source, 'docker', None, True, home, unreadable)
    return [value for flag, value in pairwise(args) if flag == '-c']


def _entries(home: Path, tmp_path: Path) -> set[str]:
    """The entries the profile of a build with *home* denies."""
    return {str(path) for path in _denied('codex', _options(home, tmp_path))}


def _covers(entry: str, path: Path) -> bool:
    """As Codex 0.177.1 reads a deny entry: one with `*`, `?`, `[` or `]` in it is a glob, in
    which `**` crosses folders, `*` and `?` do not, `[...]` is a class and `[!...]` the class of
    every other character; one without names a path and all below it."""
    if not _GLOB.search(entry):
        return path == Path(entry) or Path(entry) in path.parents
    regex, end = '', 0
    for token in _TOKEN.finditer(entry):
        part = _REGEX.get(token[0]) or f'[{re.sub("^!", "^", re.escape(token[0][1:-1]))}]'
        regex, end = regex + re.escape(entry[end : token.start()]) + part, token.end()
    return re.fullmatch(regex + re.escape(entry[end:]), str(path)) is not None


def _nothing_misread(denied: set[str]) -> bool:
    """_covers has neither `{a,b}` nor backslash escapes, which Codex's glob has: in a glob,
    no brace or backslash may stay outside a class."""
    outside = (re.sub(r'\[[^\]]*\]', '', entry) for entry in denied if _GLOB.search(entry))
    return not any(re.search(r'[{}\\]', text) for text in outside)


def test_codex_commands_cannot_read_the_copy_of_another_build_that_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = tmp_path / 'builds'
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds))
    # One of the two fixes checked with the real `codex sandbox` 0.177.1.
    assert f'{builds.resolve()}/*/home/auth.json' in _entries(
        builds / ('0' * 32) / 'home', tmp_path
    )


@pytest.mark.parametrize(
    ('name', 'decoy'),
    [
        ('b[1]', 'b1'),
        ('b[!x]', 'bq'),
        ('b{1,2}', 'b1'),
        ('b*x', 'bQQx'),
        ('b?x', 'bQx'),
        ('b\\x', 'bx'),
        ('b\\[1]', 'b\\1'),
    ],
)
def test_every_copy_stays_denied_when_the_builds_folder_name_has_a_glob_character(
    name: str, decoy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With these entries written as paths, the real `codex sandbox` 0.177.1 let a build's
    commands read their own copy and another build's under a builds folder named `b[1]`,
    `b[!x]` or `b\\[1]`, and another build's under `b{1,2}` or `b\\x`. An entry names its path
    alone: the copy in a *decoy* folder, which the name read as a pattern matches, stays out."""
    builds = tmp_path / name
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'host-codex'))
    denied = _entries(builds / ('b' * 32) / 'home', tmp_path)
    for copy in (builds / ('b' * 32) / 'home/auth.json', builds / ('a' * 32) / 'home/auth.json'):
        assert any(_covers(entry, copy) for entry in denied), copy
    other = tmp_path / decoy / ('a' * 32) / 'home/auth.json'
    assert not any(_covers(entry, other) for entry in denied), other
    assert _nothing_misread(denied)


@pytest.mark.parametrize('name', ['codex[1]', 'codex[1', 'codex]1', 'codex*x', 'codex?x'])
def test_the_host_login_stays_denied_when_its_codex_home_name_has_a_glob_character(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host Codex home named `codex[1]`, written as a path, let a build's commands read the
    host's login. Codex keeps its sessions a folder down, which a glob ending in /* leaves out."""
    host = tmp_path / name
    monkeypatch.setenv('CODEX_HOME', str(host))
    denied = _entries(tmp_path / 'builds' / ('b' * 32) / 'home', tmp_path)
    for login in (host / 'auth.json', host / 'sessions' / 'rollout.jsonl'):
        assert any(_covers(entry, login) for entry in denied), login


@pytest.mark.parametrize('name', ['codex{a,b}', 'codex\\x'])
def test_a_codex_home_that_codex_reads_as_a_path_is_one_entry(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Braces and a backslash make no glob: the real `codex sandbox` 0.177.1 denies all below
    such a home from this one entry. A glob would need /** as well, which Codex on Linux expands
    to each file under the home before every command."""
    host = tmp_path / name
    monkeypatch.setenv('CODEX_HOME', str(host))
    denied = _entries(tmp_path / 'builds' / ('b' * 32) / 'home', tmp_path)
    assert [entry for entry in denied if entry.startswith(str(host))] == [str(host)]


def test_a_codex_home_with_a_glob_character_is_denied_with_all_below_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entries themselves: in a glob only /** names every depth below a folder."""
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex[1]'))
    escaped = f'{tmp_path.resolve()}/codex[[]1[]]'
    denied = _entries(tmp_path / 'builds' / ('b' * 32) / 'home', tmp_path)
    assert {escaped, f'{escaped}/**'} <= denied


@pytest.mark.parametrize('name', ['home', 'home{x}', 'home\\x'])
def test_no_plain_folder_gets_a_globstar(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex 0.177.1 reads only `*`, `?`, `[` and `]` as glob characters: it denies a path
    without them, also a folder that exists such as ~/.codex, with all below it. On Linux it
    expands the deny globs before every command and stops past 8192 matches of them all
    together, so no such path gets /**, also under a home folder named `home{x}`."""
    host = tmp_path / name
    for folder in ('.codex', '.claude', '.ssh', 'projects/ws', 'projects/big'):
        (host / folder).mkdir(parents=True)
    monkeypatch.setenv('HOME', str(host))
    home = host / '.deepgym' / 'builds' / ('b' * 32) / 'home'
    unreadable = unreadable_paths(host / 'projects/ws', home, _REMOTE, None, sys.executable, {})

    args = sandbox_args('codex', _REMOTE, 'docker', None, True, home, unreadable)
    denied = _denied('codex', args)

    assert {(host / '.codex').resolve(), (host / 'projects/big').resolve()} <= denied
    assert not [path for path in denied if path.name == '**']


def test_every_codex_config_option_is_toml_for_a_path_outside_the_basic_plane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = tmp_path / 'builds-\N{GRINNING FACE}'
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds))
    for value in _options(builds / ('0' * 32) / 'home', tmp_path):
        tomllib.loads(value)  # Codex reads each -c value as TOML and exits 1 on an error.


def test_a_codex_build_lists_no_plugins_of_the_account(tmp_path: Path) -> None:
    """With a ChatGPT login, Codex would list the account's installed plugins at start."""
    assert 'features.plugins=false' in _options(tmp_path / 'home', tmp_path)
