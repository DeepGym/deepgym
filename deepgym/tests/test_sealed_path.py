"""The in-sandbox check that only root can change what TRUSTED_PATH finds."""

import os
import pwd
import re
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.sandboxes import sealed_path
from deepgym.sandboxes.sealed_path import (
    UnsealedError,
    _give_to_root,
    check,
)
from deepgym.session import _SEALED_PATH_CHECK


@pytest.fixture(name='image')
def image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict]:
    """A root-built image under tmp_path, as lstat reports it: tmp_path, the folders above
    it and everything in it are owned by root, with their real types and modes. Map a path
    to a uid in the returned dict to change its owner, or to an OSError to fail its lstat."""
    base = tmp_path.resolve()
    owners: dict[Path, int | OSError] = {}
    real_lstat = os.lstat

    def lstat(path: str) -> os.stat_result:
        owner = owners.get(Path(path), 0)
        if isinstance(owner, OSError):
            raise owner
        if not Path(path).is_relative_to(base):
            return os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 1, 0, 0, 0, 0, 0, 0))
        info = real_lstat(path)
        return os.stat_result((*info[:4], owner, *info[5:]))

    monkeypatch.setattr(sealed_path, 'lstat', lstat)
    usr = base / 'usr'
    (usr / 'bin').mkdir(parents=True)
    (base / 'opt').mkdir()
    for folder in (usr, usr / 'bin', base / 'opt'):
        folder.chmod(0o755)
    (usr / 'bin' / 'date').write_text('#!/bin/sh\n')
    (usr / 'bin' / 'date').chmod(0o755)
    return base, owners


def _layout(case: str, base: Path, owners: dict) -> tuple[list[Path], Path | str | None]:
    """Change the image for *case*; return the folders to check and what the check must
    name as changeable (None if it must pass)."""
    usr, opt = base / 'usr', base / 'opt'
    bin_, date = usr / 'bin', usr / 'bin' / 'date'
    if case == 'missing folder':
        return [usr / 'sbin'], None
    if case == 'linked folder':  # /bin -> usr/bin, as in merged-/usr images
        (base / 'bin').symlink_to('usr/bin')
        return [base / 'bin'], None
    if case == 'dangling link':
        (bin_ / 'gone').symlink_to(opt / 'gone')
    elif case == 'world-writable folder':
        bin_.chmod(0o777)
        return [bin_], bin_
    elif case == 'group-writable folder':
        bin_.chmod(0o775)
        return [bin_], bin_
    elif case == 'folder owned by another user':
        owners[bin_] = 1000
        return [bin_], bin_
    elif case == 'writable folder above':
        usr.chmod(0o777)
        return [bin_], usr
    elif case == 'writable program':
        date.chmod(0o777)
        return [bin_], date
    elif case == 'program owned by another user':
        owners[date] = 1000
        return [bin_], date
    elif case == 'folder linked into a writable folder':
        (opt / 'bin').mkdir(mode=0o755)
        opt.chmod(0o777)
        (base / 'local').symlink_to(opt / 'bin')
        return [base / 'local'], opt
    elif case == 'program linked into a writable folder':
        (opt / 'tool').write_text('#!/bin/sh\n')
        (opt / 'tool').chmod(0o755)
        opt.chmod(0o777)
        (bin_ / 'tool').symlink_to(opt / 'tool')
        return [bin_], opt
    elif case == 'link loop':
        (bin_ / 'loop').symlink_to('loop')
        return [bin_], 'links resolving'
    elif case == 'unreadable entry':
        owners[date] = PermissionError(13, 'Permission denied', str(date))
        return [bin_], 'Permission denied'
    elif case == 'folder that is a file':
        return [date], 'Not a directory'
    elif case == 'path through a program':  # the kernel refuses /usr/bin/date/..
        (base / 'up').symlink_to(f'{date}/..')
        return [base / 'up'], 'is not a folder'
    return [bin_], None


@pytest.mark.parametrize(
    'case',
    [
        'sealed', 'missing folder', 'linked folder', 'dangling link',
        'world-writable folder', 'group-writable folder', 'folder owned by another user',
        'writable folder above', 'writable program', 'program owned by another user',
        'folder linked into a writable folder', 'program linked into a writable folder',
        'link loop', 'unreadable entry', 'folder that is a file', 'path through a program',
    ],
)  # fmt: skip
def test_check_passes_only_what_root_alone_can_change(image: tuple[Path, dict], case: str) -> None:
    """Everything that leads to a program, and the program, must be root's alone; a link is
    followed, and whatever can't be checked fails."""
    folders, changeable = _layout(case, *image)
    if changeable is None:
        check([str(folder) for folder in folders])
        return
    named = re.escape(f'{changeable} is owned by') if isinstance(changeable, Path) else changeable
    with pytest.raises((UnsealedError, OSError), match=named):
        check([str(folder) for folder in folders])


@pytest.mark.parametrize('writable', [False, True], ids=['sealed', 'unsealed'])
def test_script_prints_sealed_or_says_why(
    image: tuple[Path, dict],
    writable: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """The source setup sends runs as ``__main__``: it prints exactly ``sealed`` and exits 0,
    or says why not and exits 1. It sees the image through the same faked lstat."""
    base, _ = image
    bin_ = base / 'usr' / 'bin'
    if writable:
        bin_.chmod(0o777)
    code = 0
    with monkeypatch.context() as patched:
        patched.setattr(os, 'lstat', sealed_path.lstat)  # what the script imports from os
        patched.setattr(sys, 'argv', ['-c', str(bin_), str(base / 'usr' / 'sbin')])
        try:
            exec(compile(_SEALED_PATH_CHECK, '<setup>', 'exec'), {'__name__': '__main__'})
        except SystemExit as exc:
            code = exc.code
    if writable:
        why = f'{bin_} is owned by uid 0 with mode drwxrwxrwx'
        expected = (1, f'root would run what others can change: {why}\n')
    else:
        expected = (0, f'{sealed_path.SEALED}\n')
    assert (code, capsys.readouterr().out) == expected


def test_python_runs_the_script_as_setup_does(tmp_path: Path) -> None:
    """``python3 -I -c <source>`` runs it. A world-writable folder fails on any host,
    whatever the folders above it are, so this holds wherever the tests run."""
    folder = tmp_path / 'bin'
    folder.mkdir()
    folder.chmod(0o777)
    done = subprocess.run(
        [sys.executable, '-I', '-c', _SEALED_PATH_CHECK, str(folder)],
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert (done.returncode, done.stderr) == (1, '')
    assert done.stdout.startswith('root would run what others can change: ')


@pytest.fixture(name='given')
def given(image: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """The owner changes the fix makes, in order; each is what lstat then reports."""
    _, owners = image
    calls: list[tuple] = []

    def lchown(path: str, uid: int, gid: int) -> None:
        calls.append((path, uid, gid))
        owners[Path(path)] = uid

    monkeypatch.setattr(os, 'lchown', lchown)
    return calls


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.mark.parametrize('bits', [0o4755, 0o2755, 0o6755], ids=['setuid', 'setgid', 'both'])
def test_fix_gives_root_a_program_another_uid_left_behind_a_link(
    image: tuple[Path, dict], given: list[tuple], bits: int
) -> None:
    """As an installer root ran leaves it: /usr/bin/uv links to a program a uid with no
    account owns. The check alone changes nothing; the fix gives it to root, setuid and
    setgid gone with its old owner, and the check then passes."""
    base, owners = image
    bin_, local = base / 'usr' / 'bin', base / 'root' / '.local' / 'bin'
    local.mkdir(parents=True)
    for folder in (base / 'root', local.parent, local):
        folder.chmod(0o755)
    uv = local / 'uv'
    uv.write_text('#!/bin/sh\n')
    os.chown(uv, -1, os.getgid())  # a group of ours, or chmod drops setgid on some hosts
    uv.chmod(bits)
    owners[uv] = 1001
    (bin_ / 'uv').symlink_to(uv)
    with pytest.raises(UnsealedError, match=re.escape(f'{uv} is owned by uid 1001')):
        check([str(bin_)])
    assert (given, _mode(uv)) == ([], bits)
    check([str(bin_)], fix=_give_to_root)
    assert (given, _mode(uv)) == ([(str(uv), 0, 0)], 0o755)
    check([str(bin_)])


def test_fix_closes_group_and_other_writes_on_root_s_own(
    image: tuple[Path, dict], given: list[tuple]
) -> None:
    base, _ = image
    bin_ = base / 'usr' / 'bin'
    bin_.chmod(0o777)
    (bin_ / 'date').chmod(0o4777)
    check([str(bin_)], fix=_give_to_root)
    assert (given, _mode(bin_), _mode(bin_ / 'date')) == ([], 0o755, 0o4755)


@pytest.mark.parametrize('kind', ['shared folder', 'pipe'])
def test_fix_refuses_what_root_cannot_take_without_breaking_it(
    image: tuple[Path, dict], given: list[tuple], kind: str
) -> None:
    """A sticky folder others share and anything but a file or folder are left as they are,
    and the reason names them. Another account's home folder is the next test's."""
    base, _ = image
    bin_, place = base / 'usr' / 'bin', base / 'opt' / 'place'
    if kind == 'pipe':
        os.mkfifo(place)
        place.chmod(0o666)
        (bin_ / 'tool').symlink_to(place)
        reason = f'{place} is not a file or folder'
    else:
        place.mkdir()
        place.chmod(0o1777)
        (place / 'tool').write_text('#!/bin/sh\n')
        (place / 'tool').chmod(0o755)
        (bin_ / 'tool').symlink_to(place / 'tool')
        reason = f'{place} is a shared folder'
    before = _mode(place)
    with pytest.raises(UnsealedError, match=re.escape(reason)):
        check([str(bin_)], fix=_give_to_root)
    assert (given, _mode(place)) == ([], before)


@pytest.mark.parametrize(
    ('owner', 'mode', 'refused'),
    [(0, 0o755, False), (1000, 0o755, True), (0, 0o775, True)],
    ids=['root owns the home', 'the account owns the home', 'others can write the home'],
)
def test_fix_takes_a_program_in_an_account_s_home_only_if_root_alone_has_the_home(
    image: tuple[Path, dict],
    given: list[tuple],
    monkeypatch: pytest.MonkeyPatch,
    owner: int,
    mode: int,
    refused: bool,
) -> None:
    """Taking the account's program in its home only takes rights away, so root gets it where
    root alone has the home folder. A home folder that would need a change is left as it is."""
    base, owners = image
    bin_, home = base / 'usr' / 'bin', base / 'opt' / 'home'
    tool = home / 'bin' / 'tool'
    tool.parent.mkdir(parents=True)
    tool.write_text('#!/bin/sh\n')
    for path, path_mode in ((home, mode), (tool.parent, 0o755), (tool, 0o755)):
        path.chmod(path_mode)
    owners.update({home: owner, tool.parent: 1000, tool: 1000})
    (bin_ / 'tool').symlink_to(tool)
    monkeypatch.setattr(pwd, 'getpwall', lambda: [SimpleNamespace(pw_uid=1000, pw_dir=str(home))])
    if refused:
        with pytest.raises(UnsealedError, match=re.escape(f'{home} is the home folder of')):
            check([str(bin_)], fix=_give_to_root)
        assert (given, _mode(home)) == ([], mode)
        return
    check([str(bin_)], fix=_give_to_root)
    assert given == [(str(tool.parent), 0, 0), (str(tool), 0, 0)]


@pytest.mark.parametrize(
    ('flags', 'owner'),
    [(['--fix'], 1001), (['--fix'], 995), (['--agent', '995', '995'], 1001)],
    ids=['a build', 'a build, whoever owns it', 'a session'],
)
def test_script_fixes_with_its_flag_then_prints_sealed(
    image: tuple[Path, dict],
    given: list[tuple],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    flags: list[str],
    owner: int,
) -> None:
    """The flags come before the folders, as an image build or a session's setup sends them."""
    base, owners = image
    bin_ = base / 'usr' / 'bin'
    owners[bin_ / 'date'] = owner
    with monkeypatch.context() as patched:
        patched.setattr(os, 'lstat', sealed_path.lstat)
        patched.setattr(sys, 'argv', ['-c', *flags, str(bin_)])
        exec(compile(_SEALED_PATH_CHECK, '<build>', 'exec'), {'__name__': '__main__'})
    assert (capsys.readouterr().out, given) == (
        f'{sealed_path.SEALED}\n',
        [(str(bin_ / 'date'), 0, 0)],
    )
