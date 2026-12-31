"""The system's folders a build's commands read, on macOS and on Linux."""

import sys
from pathlib import Path

import pytest

from deepgym.factory import builder_system
from deepgym.factory.builder_system import selected_tools, system_libraries, system_paths

_MACOS = ('/bin', '/sbin', '/usr/bin', '/usr/sbin', '/usr/lib', '/usr/libexec', '/usr/share')
_MACOS += ('/System', '/Library/Apple', '/private/etc', '/dev', '/etc', '/tmp', '/var')
_LINUX = ('/bin', '/sbin', '/usr', '/etc', '/lib', '/lib64', '/nix/store', '/dev', '/proc')


@pytest.mark.parametrize(('platform', 'expected'), [('darwin', _MACOS), ('linux', _LINUX)])
def test_claude_code_commands_read_the_folders_a_process_needs_to_start(
    platform: str, expected: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Written out, so a folder added or widened fails here. On macOS /tmp and /var are links,
    whose own entries Claude Code then allows, not where they lead."""
    monkeypatch.setattr(sys, 'platform', platform)

    assert system_paths() == expected


@pytest.mark.skipif(sys.platform != 'darwin', reason='these are folders of macOS')
def test_the_libraries_of_perl_expect_and_ruby_are_read_on_macos() -> None:
    """Written out, so a folder added or widened fails here."""
    libraries = ['/System/Library/Perl', '/System/Library/Tcl', '/Library/Ruby']

    assert [str(path) for path in system_libraries()] == libraries


def test_the_developer_tools_are_read_where_their_links_lead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/usr/bin/git and the other developer tools of macOS run what the link in
    /private/var/select names, or on an older system the link in /private/var/db."""
    select, tools = tmp_path / 'select', tmp_path / 'CommandLineTools'
    select.mkdir()
    tools.mkdir()
    (select / 'developer_dir').symlink_to(tools)
    older = tmp_path / 'xcode_select_link'
    monkeypatch.setattr(builder_system, '_SELECT', select)
    monkeypatch.setattr(builder_system, '_DEVELOPER', (select / 'developer_dir', older))

    assert selected_tools() == [select, tools.resolve()]
    older.symlink_to(tmp_path / 'Xcode.app')  # To a folder that is gone.
    assert selected_tools() == [select, older, tools.resolve(), (tmp_path / 'Xcode.app').resolve()]


def test_a_system_without_developer_links_adds_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder_system, '_SELECT', tmp_path / 'select')
    developer = (tmp_path / 'select' / 'developer_dir', tmp_path / 'xcode_select_link')
    monkeypatch.setattr(builder_system, '_DEVELOPER', developer)

    assert selected_tools() == []
