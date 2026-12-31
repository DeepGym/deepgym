"""The agent of a build reads no folder of another build."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.factory import builder_start, builder_system
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder_sandbox import sandbox_args
from deepgym.factory.builder_source import AgentRefusedError, check_source
from deepgym.factory.builds_apart import other_builds
from tests import test_builder
from tests.test_build_ending import _record
from tests.test_builder_reads import claude_reads, codex_profile

pytestmark = test_builder.pytestmark  # The host's home is the test's folder, and it runs Linux.
source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
_CURE = 'the builds another folder: DEEPGYM_BUILDS_DIR=/some/other/folder deepgym build ...'
_BUILD = 'a' * 32


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home folder that holds the folder of all builds, as it does by default, with one in it.
    HOME is a link to it."""
    monkeypatch.delenv('DEEPGYM_BUILDS_DIR')
    made = tmp_path.resolve() / 'user'
    builds = made / '.deepgym' / 'builds'
    (builds / _BUILD / 'home' / 'sessions').mkdir(parents=True)
    (builds / f'{_BUILD}.json').write_text(_record(id=_BUILD).model_dump_json())
    (made / 'project').mkdir()
    (made.parent / 'link').symlink_to(made)
    monkeypatch.setenv('HOME', str(made.parent / 'link'))
    return made


@pytest.mark.parametrize('agent', ['claude', 'codex'])
@pytest.mark.parametrize('folder', ['user', 'link', 'user/.deepgym'])
def test_on_linux_a_source_that_holds_the_builds_is_refused_before_anything_is_made(
    folder: str,
    agent: str,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    host_cli = Mock()
    monkeypatch.setattr('deepgym.factory.builder.host_cli', host_cli)
    (cwd := home.parent / 'elsewhere').mkdir()
    monkeypatch.chdir(cwd)
    before = sorted(home.parent.rglob('*'))
    args = ['deepgym', 'build', f'../{folder}', '--agent', agent, '--headless']
    monkeypatch.setattr(sys, 'argv', args)

    with pytest.raises(SystemExit) as ended:
        main()

    assert ended.value.code == 2
    assert capsys.readouterr().err == (
        f'Error: DeepGym keeps its builds in {home}/.deepgym/builds, inside the folder you build '
        'from. On Linux the two must be apart.\n'
        f'Build from the folder of your project, or give {_CURE}\n'
    )
    host_cli.assert_not_called()  # So nobody looked for a login.
    assert sorted(home.parent.rglob('*')) == before


@pytest.mark.parametrize('agent', ['claude', 'codex'])
@pytest.mark.parametrize('system', [False, True], ids=['in the source', 'in a system folder'])
def test_the_same_build_starts_once_the_builds_have_another_folder(
    system: bool, agent: str, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The usual folder, where a build that is given no other one keeps its files, is then closed
    to this build's agent. Neither of the two folders is there before."""
    test_builder._install(agent, source, 'good', tmp_path, monkeypatch)
    home = source
    if system:  # As in an image with the home folder /usr/src/app. This Python is elsewhere.
        (home := tmp_path / 'usr/src/app').mkdir(parents=True)
        monkeypatch.setattr(builder_system, '_LINUX', (str(tmp_path / 'usr'),))
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.delenv('DEEPGYM_BUILDS_DIR')
    with pytest.raises(AgentRefusedError):
        builder_start.check_ready(agent, 'local') if system else check_source(agent, str(source))
    builds, workspace = tmp_path / 'some/other/folder', tmp_path / 'ws'
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(builds))
    args = ['build', str(source), '--agent', agent, '--headless', '--mode', 'local']
    args += ['--unsafe-local-qa', '--out', str(workspace)]
    monkeypatch.setattr(sys, 'argv', ['deepgym', *args])

    main()

    (record,) = load_builds(builds)
    assert (record.source, record.status) == (str(source), 'gate_passed')
    usual, argv = home / '.deepgym/builds', json.loads((workspace / 'argv.json').read_text())
    assert usual.is_dir()
    if agent == 'codex':
        assert codex_profile(argv)[str(usual)] == {'.': 'deny'}
    else:
        assert str(usual) in claude_reads(argv)['denyRead']


def test_an_agent_is_closed_out_of_each_folder_of_builds_that_is_not_its_own(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usual, chosen = home / '.deepgym/builds', home / 'chosen'
    assert other_builds(usual / _BUILD / 'home', [home]) == []
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(chosen))
    assert other_builds(chosen / _BUILD / 'home', [home / 'project', home]) == [usual]
    # A second AI has its home in a temporary folder.
    assert other_builds(home.parent / 'temp/home', [home]) == [chosen, usual]
    assert chosen.is_dir()


@pytest.mark.skipif(sys.platform != 'darwin', reason='another name is another folder here')
def test_on_macos_they_are_the_same_however_they_are_typed(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = home.with_name('USER')
    typed, usual, own = user / '.DeepGym/Builds', home / '.deepgym/builds', f'{_BUILD}/home'
    monkeypatch.setenv('HOME', str(user))
    for folder in (usual, typed, typed / own, typed / own.upper()):
        with pytest.raises(AgentRefusedError):
            check_source('codex', str(folder))
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(typed))
    assert other_builds(typed / own, [home]) == []
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(home / 'chosen'))
    assert other_builds(home / 'chosen' / own, [user]) == [usual]


def test_a_folder_of_builds_that_the_agent_does_not_read_is_none_to_make(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('HOME', str(home / 'project'))
    assert other_builds(home.parent / 'builds' / _BUILD / 'home', [home / 'project/src']) == []
    assert not (home / 'project/.deepgym').exists()


def test_one_that_cannot_be_made_stops_no_build(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As in a home folder that nobody may write in. Here a file is in the way."""
    (home / 'project/.deepgym').touch()
    monkeypatch.setenv('HOME', str(home / 'project'))
    closed = other_builds(home.parent / 'builds' / _BUILD / 'home', [home])
    assert closed == [home / 'project/.deepgym/builds']


@pytest.mark.parametrize('platform', ['linux', 'darwin'])
@pytest.mark.parametrize('chosen', ['', 'user/chosen'])
@pytest.mark.parametrize(
    'folder',
    [
        'user/.deepgym/builds',
        f'user/.deepgym/builds/{_BUILD}',
        f'user/.deepgym/builds/{_BUILD}/home',
        'user/chosen',
    ],
)
def test_the_folders_of_builds_are_no_source(
    folder: str, chosen: str, platform: str, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whichever of them this build has its own files in."""
    monkeypatch.setattr('sys.platform', platform)
    if chosen:
        monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(home.parent / chosen))
    source = str(home.parent / folder)
    if folder == 'user/chosen' and not chosen:
        return check_source('codex', source)  # Then it is a person's own.
    with pytest.raises(AgentRefusedError) as refused:
        check_source('codex', source)
    assert str(refused.value) == (
        f'The folder you build from belongs to other builds: {source}. Copy what you need into a '
        'folder of its own, and build from that one.'
    )


def test_nor_is_a_link_to_one(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (link := home.parent / 'all-builds').symlink_to(home / '.deepgym/builds')
    args = ['deepgym', 'build', str(link), '--agent', 'codex', '--headless']
    monkeypatch.setattr(sys, 'argv', args)
    with pytest.raises(SystemExit):
        main()
    assert 'Error: The folder you build from belongs to other builds: ' in capsys.readouterr().err


@pytest.mark.parametrize('agent', ['claude', 'codex'])
@pytest.mark.parametrize(
    'beside',
    [
        'project',
        '.deep',  # The name of the folder around the builds only begins so.
        '.deepgym/builds/project',  # A person's own.
        f'.deepgym/builds/{_BUILD}/home/sessions',
    ],
)
def test_any_other_source_is_none_to_refuse(beside: str, agent: str, home: Path) -> None:
    check_source(agent, str(home / beside))
    check_source(agent, 'https://example.com/lib')


def test_a_workspace_beside_the_builds_is_edited_as_any_other(home: Path) -> None:
    """Such as one that a person makes while they stand in the folder of all builds."""
    workspace = home / '.deepgym/builds/mine'
    workspace.mkdir()
    own = home / '.deepgym/builds' / _BUILD / 'home'

    args = sandbox_args(
        'claude', str(home / 'project'), 'local', True, own, (), (), workspace=workspace
    )

    assert f'"Edit(/{workspace}/**)"' in args[args.index('--settings') + 1]


@pytest.mark.parametrize('agent', ['claude', 'codex'])
def test_on_macos_a_source_may_hold_the_builds(
    agent: str, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('sys.platform', 'darwin')
    check_source(agent, str(home))


@pytest.mark.parametrize('agent', ['claude', 'codex'])
@pytest.mark.parametrize('named', ['user', 'link'])
@pytest.mark.parametrize('folder', ['prefix', 'base_prefix', 'system'])
def test_on_linux_nothing_else_that_every_agent_reads_holds_the_builds(
    folder: str, named: str, agent: str, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as the folder of a virtual environment, or /usr."""
    opened = str(home.parent / named)
    if folder == 'system':
        monkeypatch.setattr(builder_system, '_LINUX', (opened,))
    else:
        monkeypatch.setattr(sys, folder, opened)

    with pytest.raises(AgentRefusedError) as refused:
        builder_start.check_ready(agent, 'local')

    assert str(refused.value) == (
        f'DeepGym keeps its builds in {home}/.deepgym/builds, inside {opened}, which the agent '
        f'reads. On Linux the two must be apart.\nGive {_CURE}'
    )


def test_from_a_home_in_a_system_folder_only_another_folder_for_the_builds_helps(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Such as /usr/src/app, whatever the source is: here it is that home itself."""
    monkeypatch.setattr(builder_system, '_LINUX', (str(home.parent),))
    with pytest.raises(AgentRefusedError) as refused:
        check_source('codex', str(home))
    assert str(refused.value).endswith(f' On Linux the two must be apart.\nGive {_CURE}')


def test_a_look_at_the_cli_alone_is_no_build(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``deepgym screen`` looks whether Claude Code starts, from the folder that a person is in."""
    (cli := home / 'claude').write_text(f'#!{sys.executable}\nprint("2.1.358 (Claude Code)")\n')
    cli.chmod(0o755)
    monkeypatch.setattr(builder_start, 'is_script_in_front', lambda cli: False)
    assert builder_start.check_cli('claude', str(cli), str(home)) == '2.1.358 (Claude Code)'
