"""What a build agent's commands may read: the build's own files and the programs it runs.

Each CLI's sandbox denies every read, then allows back only these paths: the workspace, a
local source and its history copy, the build's launchers, this Python and the ``deepgym``
package, the programs the launchers start, the certificate files the CLI gets, and the
system's folders a process needs to start (Codex keeps its own list of those). Codex also
gets the folder of a virtual environment's Python, and the folder that holds the Python's
installation when it holds nothing but Python installations, when a link on the way to that
Python is in them. The home folder, other users' homes, /Volumes, /tmp and the rest of /opt
stay unreadable.
"""

import json
import os
import sys
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from urllib.parse import urlsplit

from deepgym.cli_codex_login import codex_home
from deepgym.factory.builder_credentials import TRUST
from deepgym.factory.builder_path import programs
from deepgym.factory.builder_system import selected_tools, system_libraries, system_paths
from deepgym.folder_links import links_to
from deepgym.judge import sandbox_python

# Where a home folder keeps logins and keys. Each stays denied inside a readable path too, as
# in a source that holds the home folder.
SECRETS = (
    '.ssh',
    '.aws',
    '.config/gcloud',
    '.config/gh',
    '.gnupg',
    '.netrc',
    '.git-credentials',
    '.docker',
    '.kube',
    '.npmrc',
    '.pypirc',
    'Library/Keychains',
    '.claude',
    '.claude.json',
    '.codex',
    '.azure',
    '.terraform.d/credentials.tfrc.json',
    '.vault-token',
    '.cargo/credentials.toml',
    '.cargo/credentials',
    '.m2/settings.xml',
    '.gradle/gradle.properties',
    '.config/rclone',
    '.config/git/credentials',
    '.zsh_history',
    '.zsh_sessions',
    '.bash_history',
    '.gemini',
    '.local/share/opencode',
    '.modal.toml',
    '.cache/huggingface/token',
    '.huggingface',
    '.config/github-copilot',
    '.pgpass',
    '.boto',
    '.s3cfg',
)
# The login file of Codex and of Claude Code in its home.
_LOGINS = ('auth.json', '.credentials.json')
# The folder on macOS that every user may write in.
_SHARED = Path('/Users/Shared')
# What uv keeps in its folder of Pythons besides the Pythons (uv 0.11.9).
_UV_OWN = frozenset({'.cache', '.gitignore', '.lock', '.temp'})


def readable_paths(
    workspace: Path,
    home: Path,
    source: str,
    history: Path | None,
    binary: str,
    env: Mapping[str, str],
) -> tuple[Path, ...]:
    """Return the paths a build's commands may read, besides the system's folders.

    They are the *workspace*, a local *source* and the *history* copy, the launchers beside
    the CLI's *home* and the git config in it, the folder that holds the ``deepgym`` package,
    this Python's environment and the Python it was made from, each whole, and the Python
    itself and the programs the launchers start as :func:`_installed` finds them, the CLI
    *binary* with its package (:func:`_packages`), macOS's developer tools when it has them, and
    the certificate files the CLI's environment *env* names, which its commands get too. No
    other folder Python imports from is readable, such as one that a .pth file of an editable
    install or PYTHONPATH adds.
    """
    local = None if urlsplit(source).scheme in {'http', 'https'} else Path(source)
    owned = [
        workspace,
        home.parent / 'bin',
        # The commands of Claude Code get no GIT_CONFIG_GLOBAL, so their git reads these.
        home / '.gitconfig',
        home / '.config' / 'git',
        Path(__file__).parents[2],
        *(Path(env[name]) for name in TRUST if env.get(name)),
        *(path for path in (history, local) if path is not None),
    ]
    found = [
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(sys.executable),
        *map(Path, programs(binary).values()),
    ]
    cli = _packages(_real(Path(binary)))
    system = [*selected_tools(), *system_libraries()]
    paths = [*map(_real, owned), *_installed(found), *cli, *system]
    return tuple(dict.fromkeys(paths))


def mounted(paths: Sequence[Path]) -> tuple[Path, ...]:
    """The *paths* that a Claude Code build names to its sandbox: all of them on macOS.

    On Linux each is a mount, and a link's holds all that the link leads to, in the link's
    place. A link in a folder that is mounted anyway is left out: the folder shows it, and bwrap
    mounts on no link, so no command would start (bubblewrap 0.12.0). So is a link that leads to
    more than the *paths*, as ~/.local/share/uv does once uv's data is kept elsewhere, its
    stored logins included: Python starts there, but not itself again.
    """
    if sys.platform != 'linux':
        return tuple(paths)
    links = {path for path in paths if path.is_symlink()}
    whole = [*map(Path, system_paths()), *(path for path in paths if path not in links)]
    kept = {link for link in links if not _in(link, whole) and _in(_real(link), whole)}
    return tuple(path for path in paths if path not in links or path in kept)


def _in(path: Path, folders: Iterable[Path]) -> bool:
    """Whether *path* is one of *folders* or in one."""
    return any(path.is_relative_to(folder) for folder in folders)


def python_folders() -> tuple[Path, ...]:
    """The folders a Codex build's commands read too, so that this Python can start itself
    again by the name the launchers give it, :func:`~deepgym.judge.sandbox_python`, as
    subprocess with sys.executable, multiprocessing and DeepGym's verifiers do: Codex follows a
    link only in a folder they may read, and given the link's own path it allows where the link
    leads, never the link (0.177.1). Two folders at most, each when a link on the way to that
    name is in it: the folder of the name, a virtual environment's bin, and the folder that
    holds the Python's installation, as uv's folder of Pythons, ~/.local/share/uv/python, holds
    the link of each minor version, when it holds nothing but Python installations
    (:func:`_pythons_only`). A link anywhere else opens nothing, nor does a folder
    :func:`_may_open` refuses: there Python cannot start itself again, unless the build reads
    that folder anyway."""
    name = Path(sandbox_python())
    allowed = {name.parent}
    installations = _real(Path(sys.base_prefix)).parent
    if _pythons_only(installations):
        allowed.add(installations)
    homes = _homes()
    folders = (link.parent for link in _links(name))
    return tuple(dict.fromkeys(f for f in folders if f in allowed and _may_open(f, homes)))


def _pythons_only(folder: Path) -> bool:
    """Whether *folder* holds Python installations alone: each of its entries, its links
    followed, a folder with a bin/python3* in it, or one of the entries uv keeps beside its
    Pythons and no link, as Codex follows a link in a folder it may read. Any other entry, or
    a folder that cannot be listed, keeps *folder* closed."""
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False
    return all(_uv_own(entry) or _installation(_real(entry)) for entry in entries)


def _uv_own(entry: Path) -> bool:
    return entry.name in _UV_OWN and not entry.is_symlink()


def _installation(path: Path) -> bool:
    """Whether *path* is a Python installation: a folder with a bin/python3* in it."""
    return any((path / 'bin').glob('python3*'))


def _homes() -> set[Path]:
    """The home folder this process runs with and each user's the system lists, their links
    followed."""
    import pwd  # not on Windows

    listed = (Path(user.pw_dir) for user in pwd.getpwall())
    return {_real(home) for home in (Path.home(), *listed) if home.is_absolute()}


def _may_open(folder: Path, homes: Iterable[Path]) -> bool:
    """Whether a build may read all of *folder*: never one of the *homes*, a folder at the top
    of one or a folder that holds one, never /Users/Shared, a folder at the top of the file
    system or the top folder of a disk, such as a disk image's in /Volumes."""
    own = _fold(folder)
    return (
        len(folder.parts) > 2
        and own != _fold(_SHARED)
        and not os.path.ismount(folder)
        and not any(home.is_relative_to(own) or own.parent == home for home in map(_fold, homes))
    )


def _fold(path: Path) -> Path:
    """*path* as macOS's file system matches a name, whatever its case and Unicode form (a
    canonical caseless match), so each spelling of a folder there compares as one. Elsewhere
    *path* itself."""
    if sys.platform != 'darwin':
        return path
    decomposed = unicodedata.normalize('NFD', str(path))
    return Path(unicodedata.normalize('NFD', decomposed.casefold()))


def unreadable_paths(home: Path, binary: str) -> tuple[Path, ...]:
    """The paths no command reads even inside a readable one, whether they exist yet or not:
    the :data:`SECRETS` in the host's home folder, the host Codex's home and the login file the
    CLI gets in its *home*. One that holds the CLI *binary* itself, as ~/.codex does with Codex's
    own installer, is each entry of it but the one with the CLI: on Linux Codex opens nothing in
    a denied folder, its own program included (0.180.0)."""
    host, program = _real(Path.home()), _real(Path(binary))
    denied = [host / name for name in SECRETS] + [codex_home(os.environ), home / 'auth.json']
    paths = (path for folder in map(_real, denied) for path in _closed(folder, program))
    return tuple(dict.fromkeys(paths))


def _closed(folder: Path, program: Path) -> list[Path]:
    """*folder*, or its entries without the way to *program* if that is in it, with the login
    files that may come to be. Any other link is left out: Codex denies where it leads, which can
    be a folder that the build reads."""
    if not program.is_relative_to(folder):
        return [folder]
    names = {entry.name for entry in folder.iterdir() if not entry.is_symlink()} | {*_LOGINS}
    return [folder / name for name in sorted(names - {program.relative_to(folder).parts[0]})]


def _installed(paths: Iterable[Path]) -> Iterator[Path]:
    """Each of *paths*, a program or the folder of one, as what starting it reads: each link on
    the way to it, then where it is with its links followed, and for a Homebrew keg each keg
    its receipt says it runs on. A link is its own entry alone, never its folder: Claude Code
    follows it, and Codex, which follows a link only in a folder it may read, none, so a
    launcher starts each program's real file. A link at the top, as /tmp is, is the system's."""
    for path in paths:
        yield from _links(path)
        real = _real(path)
        keg = _keg(real)
        yield from _kegs(keg) if keg else [real]


def _links(path: Path) -> Iterator[Path]:
    """Each link on the way to *path*, an absolute path. A link at the top, as /tmp is, is the
    system's and left out."""
    return (link for link in links_to(path) if link.parent != link.parent.parent)


def _keg(path: Path) -> Path | None:
    """The Homebrew keg, ``<prefix>/Cellar/<name>/<version>``, that holds *path*, if one does."""
    parts = path.parts
    if 'Cellar' not in parts[:-2]:
        return None
    return Path(*parts[: parts.index('Cellar') + 3])


def _kegs(keg: Path) -> Iterator[Path]:
    """*keg*, then the prefix's ``opt`` folder of links and each keg the receipt names, found
    by its link there: a receipt can name a version that was upgraded since."""
    yield keg
    try:
        receipt = json.loads((keg / 'INSTALL_RECEIPT.json').read_text(encoding='utf-8'))
        names = [entry['full_name'].rpartition('/')[2] for entry in receipt['runtime_dependencies']]
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return
    links = keg.parents[2] / 'opt'
    for name in names:
        target = _real(links / name)
        if _keg(target) == target:  # Never a folder above a keg, as a name such as .. reaches.
            yield links
            yield target


def _packages(cli: Path) -> Iterator[Path]:
    """The package of the CLI at *cli*, a real path, else *cli* alone. Codex starts its own
    program again in its sandbox, and puts the rg of its package first on its commands' PATH.

    From Homebrew or Codex's own installer the package is the folder codex-package.json marks
    (0.180.0). From npm, pnpm, bun or yarn it is the npm package and the second one with the
    program for this system, which npm -g puts inside the first and the others beside it."""
    folder = cli.parent.parent
    if (folder / 'codex-package.json').is_file() and _may_open(folder, _homes()):
        yield folder
    elif package := _npm_package(cli):
        yield package
        yield from _programs(package)
    else:
        yield cli


def _npm_package(path: Path) -> Path | None:
    """The npm package that holds *path*, if one does."""
    for folder in path.parents:
        holder = folder.parent
        if holder.name == 'node_modules' or (
            holder.name.startswith('@') and holder.parent.name == 'node_modules'
        ):
            return folder
    return None


def _programs(package: Path) -> Iterator[Path]:
    """The npm packages that *package* names for one system each and that are installed, where
    Node finds them."""
    try:
        named = json.loads((package / 'package.json').read_text(encoding='utf-8'))
        names = list(named['optionalDependencies'])
    except (OSError, ValueError, LookupError, TypeError):
        return
    for name in names:
        places = (folder / 'node_modules' / name for folder in (package, *package.parents))
        found = (_real(place) for place in places if (place / 'package.json').is_file())
        # Never a folder above a package, as a name such as .. reaches.
        if (program := next(found, None)) and _npm_package(program / 'package.json') == program:
            yield program


def _real(path: Path) -> Path:
    """*path* with its links followed. A link loop stays as it is, where Path.resolve raises
    on Python 3.12 and older."""
    return Path(os.path.realpath(path))
