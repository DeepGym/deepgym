"""The options a Codex build passes with -c: TOML that Codex reads, and a profile that keeps
the agent's commands off every build's login copy, also when a folder on its path has a glob
character in its name."""

import os
import re
import sys
from itertools import pairwise
from pathlib import Path

import pytest

from deepgym.factory.builder_reads import unreadable_paths
from deepgym.factory.builder_sandbox import sandbox_args
from tests import test_builder
from tests.test_builder_reads import codex_profile

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
_GLOB = re.compile(r'[\[\]*?]')
_TOKEN = re.compile(r'\*\*|\*|\?|\[\]?[^\]]*\]')
_REGEX = {'**': '.*', '*': '[^/]*', '?': '[^/]'}


def _options(home: Path, tmp_path: Path, readable: tuple[Path, ...] = ()) -> list[str]:
    """Each value a headless Codex build with *home* passes after -c."""
    source, unreadable = str(tmp_path / 'source'), unreadable_paths(home, os.devnull)
    args = sandbox_args(
        'codex', source, 'docker', True, home, readable, unreadable, workspace=tmp_path
    )
    return [value for flag, value in pairwise(args) if flag == '-c']


def _denies(home: Path, tmp_path: Path) -> tuple[set[str], set[str]]:
    """The globs the profile of a build with *home* denies, and the paths it denies, each in
    its table form with all below it."""
    table = codex_profile(_options(home, tmp_path))
    globs = {entry for entry, rule in table.items() if rule == 'deny' and entry[0] != ':'}
    return globs, {entry for entry, rule in table.items() if rule == {'.': 'deny'}}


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


def _nothing_misread(globs: set[str]) -> bool:
    """_covers has neither `{a,b}` nor backslash escapes, which Codex's glob has: in a glob,
    no brace or backslash may stay outside a class."""
    outside = (re.sub(r'\[[^\]]*\]', '', entry) for entry in globs)
    return not any(re.search(r'[{}\\]', text) for text in outside)


@pytest.mark.parametrize('platform', ['darwin', 'linux'])
def test_codex_commands_read_only_the_system_and_the_readable_paths(
    platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checked with the real `codex sandbox` (test_builder_reads_cli.py): a command reads
    nothing at first, then Codex's own list of the system's folders and each readable path
    but a link, and in those no denied path nor the login copy of any build in its builds
    folder: on Linux no build reads a folder that holds one (test_builder_apart.py). On macOS
    Codex lets commands read and write /tmp and /var/tmp unless denied. The CLI reads its login
    itself, outside the sandbox."""
    monkeypatch.setattr('sys.platform', platform)
    home = tmp_path / 'builds' / ('0' * 32) / 'home'
    readable = (tmp_path / 'ws', tmp_path / 'link')
    readable[0].mkdir()
    readable[1].symlink_to(readable[0])  # Codex would read it as where it leads.
    unreadable = (tmp_path / '.ssh', home / 'auth.json')

    args = sandbox_args(
        'codex', str(tmp_path), 'docker', True, home, readable, unreadable, workspace=tmp_path
    )

    others = home.parent.parent.resolve() / '*' / 'home' / 'auth.json'
    copies = f'"{others}" = "deny", ' if platform == 'darwin' else ''
    tmp = '"/private/var/tmp" = "deny", ' if platform == 'darwin' else ''
    denied = ', '.join(f'"{path}" = {{"." = "deny"}}' for path in unreadable)
    expected = (
        f'{{":root" = "deny", ":minimal" = "read", ":slash_tmp" = "deny", {tmp}'
        f'"{readable[0]}" = {{"." = "read"}}, {copies}{denied}}}'
    )
    assert f'permissions.deepgym_build.filesystem={expected}' in args
    # With a ChatGPT login, Codex's apps would add an MCP server the profile does not cover.
    assert ('-c', 'features.apps=false') in pairwise(args)


def test_codex_commands_cannot_read_the_copy_of_another_build_that_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('sys.platform', 'darwin')
    builds = tmp_path / 'builds'
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds))
    # One of the two fixes checked with the real `codex sandbox` 0.177.1.
    globs, _ = _denies(builds / ('0' * 32) / 'home', tmp_path)
    assert globs == {f'{builds.resolve()}/*/home/auth.json', '/private/var/tmp'}


def test_on_linux_codex_has_no_pattern_to_look_for(tmp_path: Path) -> None:
    """It would look through the folders of all builds before each command, and start none when a
    file there goes away meanwhile (0.180.0)."""
    assert _denies(tmp_path / 'builds' / ('0' * 32) / 'home', tmp_path)[0] == set()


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
    monkeypatch.setattr('sys.platform', 'darwin')
    builds = tmp_path / name
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'host-codex'))
    globs, _ = _denies(builds / ('b' * 32) / 'home', tmp_path)
    for copy in (builds / ('b' * 32) / 'home/auth.json', builds / ('a' * 32) / 'home/auth.json'):
        assert any(_covers(entry, copy) for entry in globs), copy
    other = tmp_path / decoy / ('a' * 32) / 'home/auth.json'
    assert not any(_covers(entry, other) for entry in globs), other
    assert _nothing_misread(globs)


@pytest.mark.parametrize(
    'name', ['codex[1]', 'codex[1', 'codex]1', 'codex*x', 'codex?x', 'codex{a,b}', 'codex\\x']
)
def test_a_host_codex_home_is_one_entry_whatever_its_name(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In its table form an entry names its path, with * ? [ ] { } and backslashes as they
    are, and denies all below it: the real `codex sandbox` 0.177.1 refused a login in a Codex
    home named `codex[1]` inside a readable folder (test_builder_reads_cli.py). A glob would
    need /** too, which Codex on Linux expands to each file under the home before every
    command, and it stops past 8192 matches."""
    host = tmp_path / name
    monkeypatch.setenv('CODEX_HOME', str(host))
    globs, paths = _denies(tmp_path / 'builds' / ('b' * 32) / 'home', tmp_path)
    assert str(host.resolve()) in paths
    assert not [entry for entry in globs if entry.startswith(str(tmp_path.resolve() / 'codex'))]


def test_a_path_with_del_in_its_name_keeps_the_profile_valid(tmp_path: Path) -> None:
    """TOML refuses DEL (U+007F) as it is in a string, and Codex then refuses its config."""
    source = tmp_path / 'notes\x7f'
    profile = codex_profile(_options(tmp_path / 'b' / 'home', tmp_path, (source,)))
    assert profile[str(source)] == {'.': 'read'}


def test_every_codex_config_option_is_toml_for_a_path_outside_the_basic_plane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = tmp_path / 'builds-\N{GRINNING FACE}'
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds))
    for value in _options(builds / ('0' * 32) / 'home', tmp_path, (builds / 'ws',)):
        tomllib.loads(value)  # Codex reads each -c value as TOML and exits 1 on an error.


@pytest.mark.parametrize(
    ('source', 'host', 'clones'),
    [
        ('https://GitHub.com/un33k/python-slugify', 'github.com', True),
        ('https://127.0.0.1:8443/team/project.git', '127.0.0.1', True),
        ('http://127.0.0.1:3000/team/project.git', '127.0.0.1', False),
        # With hooks, Codex would refuse the source's own address.
        ('https://registry.npmjs.org/@babel%2fcore', 'registry.npmjs.org', False),
        ('https://example.com/a;b', 'example.com', False),
        ('https://example.com/100%25', 'example.com', False),
        ('https://example.com/100%', 'example.com', False),
        ('https://example.com/page?next=%2Fa', 'example.com', True),
    ],
)
def test_codex_commands_only_read_from_the_host_of_a_source_at_an_address(
    source: str, host: str, clones: bool, tmp_path: Path
) -> None:
    """Checked with the real `codex sandbox`: test_builder_codex_network_cli.py."""
    args = sandbox_args(
        'codex', source, 'docker', True, tmp_path / 'home', (), (), workspace=tmp_path
    )
    network = codex_profile(args, 'network')
    hooks = network.pop('mitm', {'hooks': {}})['hooks'].values()
    assert network == {
        'enabled': True,
        'mode': 'full' if clones else 'limited',  # Limited lets only requests that read through.
        'allow_local_binding': False,
        'domains': {host: 'allow'},
    }
    allowed = [(hook['host'], hook['methods'], hook['path_prefixes']) for hook in hooks]
    reads = [(host, ['GET', 'HEAD'], ['/']), (host, ['POST'], ['pattern:/**/git-upload-pack'])]
    assert allowed == (reads if clones else [])


def test_codex_commands_have_no_network_with_a_local_source(tmp_path: Path) -> None:
    assert codex_profile(_options(tmp_path / 'home', tmp_path), 'network') == {'enabled': False}


def test_a_codex_build_never_asks_to_leave_its_sandbox(tmp_path: Path) -> None:
    """Checked with the real Codex: test_builder_codex_cli.py."""
    options = _options(tmp_path / 'home', tmp_path)
    assert {'approval_policy="never"', 'approvals_reviewer="user"'} <= set(options)


def test_a_codex_build_has_no_web_search_and_asks_for_no_switches(tmp_path: Path) -> None:
    """A web search runs at OpenAI (the real Codex: test_builder_codex_cli.py), and a switch
    set on a server could change Codex's sandbox."""
    options = _options(tmp_path / 'home', tmp_path)
    assert {'web_search="disabled"', 'features.statsig_gates=false'} <= set(options)


def test_a_codex_build_lists_no_plugins_of_the_account(tmp_path: Path) -> None:
    """With a ChatGPT login, Codex would list the account's installed plugins at start."""
    assert 'features.plugins=false' in _options(tmp_path / 'home', tmp_path)
