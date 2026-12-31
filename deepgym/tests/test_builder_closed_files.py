"""What a build closes to the agent's commands is closed to Claude Code's own file tools too."""

import json
import sys
from pathlib import Path

import pytest

from deepgym.cli import main
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder_sandbox import sandbox_args
from tests import test_builder
from tests.test_builder_reads import claude_reads

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.
_LOGINS = '*/home/auth.json'  # In the folder of all builds.


def _closed(argv: list[str]) -> list[str]:
    """What the rules in Claude Code's arguments close to its file tools."""
    rules = json.loads(argv[argv.index('--settings') + 1])['permissions']['deny']
    return [rule.removeprefix('Read(/')[:-1] for rule in rules if not rule.startswith('Bash(git')]


def _build(source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Build from *source* with a Claude Code that ends at once, and return its arguments."""
    test_builder._install('claude', source, 'crash', tmp_path, monkeypatch)
    workspace = tmp_path / 'ws'
    args = ['deepgym', 'build', str(source), '--agent', 'claude', '--headless', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(workspace)])
    with pytest.raises(SystemExit):
        main()
    return json.loads((workspace / 'argv.json').read_text())


@pytest.mark.parametrize('headless', [False, True], ids=['terminal', 'headless'])
def test_each_closed_path_in_a_readable_folder_is_closed_to_the_file_tools(
    headless: bool, tmp_path: Path
) -> None:
    user, workspace = tmp_path / 'u[1]*', tmp_path / 'ws'
    builds = user / '.deepgym' / 'builds'
    argv = sandbox_args(
        'claude',
        str(user),
        'local',
        headless,
        builds / ('a' * 32) / 'home',
        [workspace, user, user / '.docker'],
        [user / '.ssh', user / 'x\\y', user / '.docker', tmp_path / 'elsewhere'],
        workspace=workspace,
    )

    closed = ['.ssh', 'x' + '\\' * 4 + 'y', f'.deepgym/builds/{_LOGINS}']
    named = tmp_path / r'u\[1\]\*'  # As in the rule for a source.
    assert _closed(argv) == [f'{named}/{path}' for path in closed]


@pytest.mark.parametrize('home', ['elsewhere', 'around the source', 'the source is one of them'])
def test_a_build_from_any_other_folder_has_no_such_rule(
    home: str, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also if a person builds from a folder such as ~/.claude itself."""
    if home == 'around the source':
        monkeypatch.setenv('HOME', str(source.parent))
    if home == 'the source is one of them':
        monkeypatch.setenv('HOME', str(source.parent))
        source = source.rename(source.with_name('.claude'))
    assert _closed(_build(source, tmp_path, monkeypatch)) == []


def test_a_source_that_holds_the_home_folder_keeps_its_logins_closed(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('HOME', str(source))
    argv = _build(source, tmp_path, monkeypatch)
    denied = [path for path in claude_reads(argv)['denyRead'] if path.startswith(f'{source}/')]
    assert _closed(argv) == denied
    assert {f'{source}/.ssh', f'{source}/.deepgym/builds'} <= set(denied)


@pytest.mark.skipif(sys.platform != 'darwin', reason='the other name is no folder on this system')
@pytest.mark.parametrize('typed', ['the source', 'the home folder', 'the folder of all builds'])
def test_on_macos_they_are_closed_however_a_folder_is_typed(
    typed: str, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sandbox gets each folder by the name that it has. The person sees the one they typed."""
    capitals = source.with_name(source.name.upper())
    given = capitals if typed == 'the source' else source
    home = capitals if typed == 'the home folder' else source
    builds = capitals if typed == 'the folder of all builds' else source
    monkeypatch.setattr('sys.platform', 'darwin')  # On Linux no source may hold the builds.
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds / 'builds'))

    argv = _build(given, tmp_path, monkeypatch)

    reads, closed = claude_reads(argv), {f'{source}/.ssh', f'{source}/builds/{_LOGINS}'}
    assert closed <= {*reads['denyRead']} and closed <= {*_closed(argv)}
    assert str(source) in reads['allowRead'] and str(capitals) not in reads['allowRead']
    (record,) = load_builds(source / 'builds')
    assert record.source == str(given) and str(given) in argv[-1]  # The prompt.
