"""What starting a program reads, as a build's commands start it: each link on the way to it as
its own entry, never the folder that holds it, then the program, and for a Homebrew keg the
kegs it runs on, never the whole prefix. For the agent's CLI: where its links lead, or all of
the npm package that holds it."""

import json
import os
from pathlib import Path

import pytest

from deepgym.factory import builder_reads
from tests import test_builder

pytestmark = test_builder.pytestmark  # The host's home is the test's folder, as there.
_RECEIPT = {
    'runtime_dependencies': [
        {'full_name': 'pcre2', 'version': '10.42'},  # Upgraded since, to 10.49.
        {'full_name': 'homebrew/core/gettext', 'version': '1.0'},
        {'full_name': '..'},
        {'full_name': 'missing'},
    ]
}


def _reads(program: Path) -> list[Path]:
    """The paths a build's commands may read to start *program*, each once."""
    return list(dict.fromkeys(builder_reads._installed([program])))


def test_on_linux_a_build_mounts_a_link_only_where_nothing_else_shows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As uv lays Python out: the environment's folder shows its links, and only the link of the
    minor version is in no folder of the build's. A link to all of uv's data, which holds its
    logins, is no part of a Python. macOS names each link."""
    data, real = tmp_path / 'disk/uv', tmp_path / 'disk/uv/python/cpython-3.12.1'
    python, minor = real / 'bin/python3.12', data / 'python/cpython-3.12'
    _file(python)
    _link(minor, 'cpython-3.12.1')
    _link(tmp_path / 'share/uv', data)
    venv = tmp_path / 'venv'
    _link(venv / 'bin/python', minor / 'bin/python3.12')
    paths = [venv, tmp_path / 'share/uv', real, venv / 'bin/python', minor, python]

    assert builder_reads.mounted(paths) == (venv, real, minor, python)
    monkeypatch.setattr('sys.platform', 'darwin')
    assert builder_reads.mounted(paths) == tuple(paths)


def _brew(prefix: Path, receipt: str | None) -> Path:
    """A Homebrew *prefix* with git, whose receipt is *receipt* (None: no receipt), the kegs
    _RECEIPT names, a keg git does not use and the prefix's etc and var: return git's link."""
    (prefix / 'opt').mkdir(parents=True)
    kegs = {'git': '2.47.1', 'pcre2': '10.49', 'gettext': '1.0', 'node': '22'}
    for name, version in kegs.items():
        (prefix / 'Cellar' / name / version / 'bin').mkdir(parents=True)
        (prefix / 'opt' / name).symlink_to(Path('..', 'Cellar', name, version))
    keg = prefix / 'Cellar' / 'git' / '2.47.1'
    (keg / 'bin' / 'git').write_text('')
    if receipt is not None:
        (keg / 'INSTALL_RECEIPT.json').write_text(receipt)
    for folder in ('bin', 'etc', 'var'):
        (prefix / folder).mkdir()
    (prefix / 'bin' / 'git').symlink_to('../Cellar/git/2.47.1/bin/git')
    return prefix / 'bin' / 'git'


def test_a_homebrew_program_opens_its_kegs_and_the_opt_folder_only(tmp_path: Path) -> None:
    """Found by their links in opt, also a keg upgraded since and one with its tap in front;
    `..` and a missing name reach no keg. The prefix itself, its bin, etc and var, and node's
    keg stay closed: the link in bin is its own entry."""
    git = _brew(tmp_path / 'brew', json.dumps(_RECEIPT))

    brew = tmp_path.resolve() / 'brew'
    kegs = [brew / 'Cellar' / name for name in ('git/2.47.1', 'pcre2/10.49', 'gettext/1.0')]
    assert _reads(git) == [brew / 'bin/git', kegs[0], brew / 'opt', *kegs[1:]]


@pytest.mark.parametrize(
    'receipt',
    [
        None,
        '{',
        '[]',
        '{"runtime_dependencies": null}',
        '{"runtime_dependencies": [{"name": "pcre2"}]}',
        '{"runtime_dependencies": [{"full_name": 5}]}',
    ],
)
def test_a_keg_without_a_receipt_it_can_read_opens_itself_alone(
    receipt: str | None, tmp_path: Path
) -> None:
    git = _brew(tmp_path / 'brew', receipt)

    brew = tmp_path.resolve() / 'brew'
    assert _reads(git) == [brew / 'bin/git', brew / 'Cellar/git/2.47.1']


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('')
    return path


def _link(path: Path, target: Path | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)
    return path


# Each layout: the program a build starts and what that reads, home being the home folder.
_LAYOUTS = {
    # GNU stow folds ~/.local/bin into a link to a dotfiles repository.
    'stow': ('.local/bin/git', ['.local/bin', 'dotfiles/bin/git']),
    'in ~': ('git', ['git', 'brew/bin/git', 'brew/Cellar/git/2.47.1']),
    'in ~/bin, to a keg': ('bin/git', ['bin/git', 'brew/Cellar/git/2.47.1']),
    'in ~/bin': ('bin/node', ['bin/node', 'opt/node/bin/node']),
    'in ~/.config': ('.config/tool/bin/x', ['.config/tool', 'dotfiles/tool/bin/x']),
    # uv keeps a Python of each minor version as a link to its latest patch release, and a
    # virtual environment's python links to that link.
    'uv': (
        'project/venv/bin/python',
        [
            'project/venv/bin/python',
            '.local/share/uv/python/cpython-3.14',
            '.local/share/uv/python/cpython-3.14.2/bin/python3.14',
        ],
    ),
}


@pytest.mark.parametrize('layout', _LAYOUTS)
def test_a_link_opens_no_folder_of_the_home_folder(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never the home folder, one of its folders or a hidden one such as ~/.local, ~/.config or
    uv's, which hold logins and keyrings: Claude Code follows a link's own entry, and a
    launcher starts each program's real file, which Codex then reads."""
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    _brew(home / 'brew', None)
    _file(home / 'dotfiles' / 'bin' / 'git')
    _link(home / '.local' / 'bin', home / 'dotfiles' / 'bin')
    _file(home / '.local' / 'share' / 'keyrings' / 'login.keyring')
    _link(home / 'git', home / 'brew' / 'bin' / 'git')
    _link(home / 'bin' / 'git', home / 'brew' / 'Cellar' / 'git' / '2.47.1' / 'bin' / 'git')
    _link(home / 'bin' / 'node', _file(home / 'opt' / 'node' / 'bin' / 'node'))
    _file(home / 'dotfiles' / 'tool' / 'bin' / 'x')
    _link(home / '.config' / 'tool', home / 'dotfiles' / 'tool')
    uv = home / '.local' / 'share' / 'uv' / 'python'
    _file(uv / 'cpython-3.14.2' / 'bin' / 'python3.14')
    _link(uv / 'cpython-3.14', 'cpython-3.14.2')
    _link(home / 'project' / 'venv' / 'bin' / 'python', uv / 'cpython-3.14/bin/python3.14')
    program, reads = _LAYOUTS[layout]

    assert _reads(home / program) == [home.resolve() / path for path in reads]


def test_a_link_loop_ends_the_walk(tmp_path: Path) -> None:
    (tmp_path / 'a').symlink_to(tmp_path / 'b')
    (tmp_path / 'b').symlink_to(tmp_path / 'a')

    assert _reads(tmp_path / 'a' / 'x')[:2] == [tmp_path.resolve() / 'a', tmp_path.resolve() / 'b']


@pytest.mark.skipif(not Path('/tmp').is_symlink(), reason='/tmp is a link on macOS only')
def test_a_link_at_the_filesystem_root_is_left_to_the_system() -> None:
    """Its folder is /, which no read may open, and the system's folders hold its entry."""
    assert _reads(Path('/tmp/x')) == [Path('/private/tmp/x')]


def _cli_reads(binary: Path, tmp_path: Path) -> list[Path]:
    """What a build whose CLI is *binary* may read and one whose CLI is /dev/null may not."""
    workspace, home, source = tmp_path / 'ws', tmp_path / 'b' / 'home', 'https://example.com/x.py'
    base = builder_reads.readable_paths(workspace, home, source, None, os.devnull, {})
    paths = builder_reads.readable_paths(workspace, home, source, None, str(binary), {})
    return [path for path in paths if path not in base]


@pytest.mark.parametrize('name', ['@openai/codex', 'codex'])
def test_a_cli_that_npm_installed_brings_its_whole_package(name: str, tmp_path: Path) -> None:
    """Codex puts the rg of its package first on its commands' PATH (0.177.1)."""
    package = tmp_path / 'lib' / 'node_modules' / name
    (package / 'bin').mkdir(parents=True)
    (package / 'bin' / 'codex.js').write_text('')
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin' / 'codex').symlink_to(package / 'bin' / 'codex.js')

    assert _cli_reads(tmp_path / 'bin' / 'codex', tmp_path) == [package.resolve()]


def test_any_other_cli_brings_itself_alone(tmp_path: Path) -> None:
    """Claude Code's own install, here in a folder whose name only looks like an npm scope."""
    cli = tmp_path / '@tools' / 'claude' / 'versions' / '2.1.346'
    cli.parent.mkdir(parents=True)
    cli.write_text('')

    assert _cli_reads(cli, tmp_path) == [cli.resolve()]
