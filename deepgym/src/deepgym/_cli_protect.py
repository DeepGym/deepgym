"""Run a CLI from copies of its programs that only root can read (sandbox-only).

The CLI supervisor (``_cli_worker.py``) loads this file, staged beside it with
``sealed_path.py``, before any of the CLI runs. Where ``fs.suid_dumpable`` is 0 or 2, the
kernel keeps a process that runs a program its user cannot read from the other processes of
that user: they cannot read or change its memory, read its environment or write through the
files it holds open, its output among them. So the CLI's own tools, which run as the same
user, cannot get into the CLI's process, nor can a process an earlier step left running.
"""

from __future__ import annotations

import os
import runpy
import shutil
import stat
from pathlib import Path

# Codex's npm launcher (its bin/codex.js) hands its process over to the binary of the platform
# package it depends on: that package and the binary's target, for each machine.
_CODEX_PLATFORMS = {
    'x86_64': ('@openai/codex-linux-x64', 'x86_64-unknown-linux-musl'),
    'aarch64': ('@openai/codex-linux-arm64', 'aarch64-unknown-linux-musl'),
}
_SUID_DUMPABLE = Path('/proc/sys/fs/suid_dumpable')
"""The kernel setting that decides whether a process running a program its user cannot read
is kept from that user (0 or 2) or not (1)."""
_READS_ANY_FILE = '-cap_1,-cap_2'
"""CAP_DAC_OVERRIDE and CAP_DAC_READ_SEARCH, by number as in ``setpriv.READ_CAPS``, taken away."""


def protect(config: dict, directory: Path) -> None:
    """Point the CLI's command line at a copy of its program that only root can read.

    The program is the binary the command names (Claude Code's), or for Codex's npm launcher
    the platform binary it would hand over to, which then runs directly, with the two
    variables the launcher sets. It is looked for only in PATH folders that root alone can
    change, and copied only if root alone can change it and every folder it is in
    (``sealed_path.py``, the setup's own rule), so nothing the agent did can be in the copy.
    ``/usr/bin/env``, which runs between the drop to the agent's user and the CLI, is copied
    and run the same way, so no process of the start is ever one the agent's user can get
    into, a process an earlier step left running included. That holds only where the kernel
    keeps such a process out of its user's reach (``fs.suid_dumpable`` at 0 or 2), so
    anything else is refused. The copies go in ``program_dir``, a new folder of root's in one
    that only root can change, which the agent can pass through but not list or write;
    ``command`` keeps the name the command line gave, for the version check's messages. The
    host asks for this (``protect``) only when the command line starts the CLI itself, not a
    wrapper.

    Raises:
        RuntimeError: On any failure, before any of the CLI runs; its message starts
            ``Could not protect the CLI``.
    """
    try:
        _point_at_copies(config, runpy.run_path(str(directory / 'sealed_path.py')))
    except Exception as exc:  # nothing of the CLI ran: on a first action, not the policy's
        raise RuntimeError(f'Could not protect the CLI: {exc}') from exc


def _point_at_copies(config: dict, sealed: dict) -> None:
    """The body of :func:`protect`, with *sealed* the loaded ``sealed_path.py``."""
    dumpable = _SUID_DUMPABLE.read_text().strip()
    if dumpable not in ('0', '2'):
        raise OSError(f'fs.suid_dumpable is {dumpable}, not 0 or 2: the agent could reach the CLI')

    def root_only(path: str) -> Path:  # where *path* leads, if root alone can change it
        real = sealed['resolve'](path) if path.startswith('/') else None
        if real is None:
            raise FileNotFoundError(f'{path} is not an absolute path that exists')
        return Path(real)

    def root_only_within(path: Path) -> None:  # and, for a folder, every folder and file in it
        root_only(str(path))
        for folder, inner, _ in os.walk(path, onerror=_raise) if path.is_dir() else ():
            sealed['check']([folder])  # the folder, what leads to it, and each entry in it
            if any(Path(folder, name).is_symlink() for name in inner):
                raise OSError(f'{folder} holds a link to a folder')

    folders = []
    for folder in config['env'].get('PATH', '').split(':'):
        try:  # each folder, and what leads to it, root's alone
            folders.append(str(root_only(folder)))
        except (OSError, sealed['UnsealedError']):
            continue
    found = shutil.which(config['argv'][0], path=':'.join(folders))
    if found is None:
        raise FileNotFoundError(f'{config["argv"][0]} is in no PATH folder only root owns')
    program = root_only(found)
    programs, helpers = [program], []
    if not _binary(program):
        if config['provider'] != 'openai':
            raise OSError(f'{program} is not a program')
        package, target = _CODEX_PLATFORMS[os.uname().machine]
        homes = [folder / 'node_modules' / package for folder in program.parents]
        home = next((h for h in homes if (h / 'package.json').is_file()), program.parents[1])
        config['env'].update(
            CODEX_MANAGED_BY_NPM='1', CODEX_MANAGED_PACKAGE_ROOT=str(program.parents[1])
        )
        program = root_only(str(home / 'vendor' / target / 'bin' / 'codex'))
        # The other program in its folder, and its parts beside that folder (its search
        # tool, say), are where Codex looks for them.
        programs = [*program.parent.iterdir()]
        helpers = [path for path in program.parent.parent.iterdir() if path != program.parent]
        for helper in helpers:
            root_only_within(helper)
    copies = Path(config['program_dir'])
    root_only(str(copies.parent))
    start = config['prefix'].index('/usr/bin/env')  # the session's: enters the work folder
    named = {**{file.name: file for file in programs}, 'env': root_only('/usr/bin/env')}
    copied = _mirrored(copies, program.parent.name, named, helpers)
    config['prefix'][start] = str(copied / 'env')
    _drop_as_the_user(config['prefix'])
    config['command'], config['argv'][0] = config['argv'][0], str(copied / program.name)


def _drop_as_the_user(prefix: list[str]) -> None:
    """Have *prefix* change to the agent's user without root's right to read any file, so that the
    kernel judges whether that user can read the program started next. Root as the agent keeps it.
    """
    for at, word in enumerate(prefix):
        if word.startswith('--reuid=') and word != '--reuid=0':
            setpriv = prefix[at - 1]
            prefix[at - 1 : at - 1] = [
                setpriv, f'--inh-caps={_READS_ANY_FILE}', f'--bounding-set={_READS_ANY_FILE}', '--',
            ]  # fmt: skip
            return


def _raise(error: OSError) -> None:
    """Fail the walk on a folder it cannot list, which it would otherwise skip."""
    raise error


def _binary(path: Path) -> bool:
    """Whether *path* starts as a Linux program does (ELF)."""
    with path.open('rb') as head:
        return head.read(4) == b'\x7fELF'


def _mirrored(folder: Path, home: str, programs: dict[str, Path], helpers: list[Path]) -> Path:
    """Make *folder*, new, with a folder *home* in it that holds copies of *programs*, each
    under its name, and link *helpers*, checked by the caller, beside *home*. Return *home*.

    The folders made and the copies are root's and 0711: other users can reach and run the
    copies but not read them, or list or change the folders. Each file copied is opened as
    checked, no link followed, and must be one only root can change.
    """
    copies = folder / home
    folder.mkdir(mode=0o711)
    copies.mkdir(mode=0o711)
    for helper in helpers:
        (folder / helper.name).symlink_to(helper)
    for name, file in programs.items():
        source = os.open(file, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            found = os.fstat(source)
            if not stat.S_ISREG(found.st_mode) or found.st_uid or found.st_mode & 0o022:
                raise OSError(f'{file} is not a file only root can change')
            target = os.open(copies / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
            with open(source, 'rb', closefd=False) as reader, open(target, 'wb') as writer:
                shutil.copyfileobj(reader, writer, 1 << 24)
            (copies / name).chmod(0o711)
        finally:
            os.close(source)
    return copies
