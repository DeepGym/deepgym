"""What the setup of a session gives root before it checks what TRUSTED_PATH finds, and what it
leaves as it is and refuses."""

import os
import pwd
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.sandboxes import sealed_path
from deepgym.sandboxes.sealed_path import UnsealedError, _give_to_root_beside, check
from deepgym.session import _SEALED_PATH_CHECK
from tests.test_sealed_path import _mode
from tests.test_sealed_path import given as given_fixture  # noqa: F401
from tests.test_sealed_path import image as image_fixture  # noqa: F401

AGENT = 995


def _set_mode(path: Path, mode: int) -> None:
    """macOS drops the setgid bit of a file in a group that isn't the caller's own."""
    os.chown(path, -1, os.getgid())
    path.chmod(mode)
    assert _mode(path) == mode


@pytest.fixture(autouse=True)
def groups(image: tuple[Path, dict], monkeypatch: pytest.MonkeyPatch) -> dict[Path, int]:
    """Map a path to its group here. The others are in 1000's, whoever runs the tests."""
    lstat, found = sealed_path.lstat, {}

    def of_group(path: str) -> os.stat_result:
        info = lstat(path)
        return os.stat_result((*info[:5], found.get(Path(path), 1000), *info[6:]))

    monkeypatch.setattr(sealed_path, 'lstat', of_group)
    return found


@pytest.mark.parametrize('owner', [503, 1000], ids=['no account', 'an account'])
def test_setup_gives_root_what_others_own(
    image: tuple[Path, dict], given: list[tuple], owner: int
) -> None:
    """As in the official Node images: /usr/local/bin/yarn links to a folder that kept the owner
    of the archive it came from. In the older ones that is the number of their own account."""
    base, owners = image
    yarn = base / 'opt' / 'yarn' / 'bin' / 'yarn'
    yarn.parent.mkdir(parents=True)
    yarn.write_text('#!/bin/sh\n')
    mine = [yarn.parent.parent, yarn.parent, yarn]
    for path, mode in zip(mine, (0o2755, 0o755, 0o755), strict=True):
        _set_mode(path, mode)
    owners.update(dict.fromkeys(mine, owner))
    (base / 'usr' / 'bin' / 'yarn').symlink_to(yarn)
    check([str(base / 'usr' / 'bin')], fix=_give_to_root_beside(AGENT, AGENT))
    assert given == [(str(path), 0, 0) for path in mine]
    assert [_mode(path) for path in mine] == [0o755] * 3


@pytest.mark.parametrize('what', ['folder', 'program'])
@pytest.mark.parametrize(('mode', 'closed'), [(0o775, 0o755), (0o770, 0o750)])
def test_setup_closes_what_only_roots_group_can_write_to(
    image: tuple[Path, dict],
    given: list[tuple],
    groups: dict[Path, int],
    mode: int,
    closed: int,
    what: str,
) -> None:
    """As ``docker-entrypoint.sh`` in the older official Node images."""
    bin_ = image[0] / 'usr' / 'bin'
    path = bin_ if what == 'folder' else bin_ / 'date'
    _set_mode(path, mode)
    groups[path] = 0
    check([str(bin_)], fix=_give_to_root_beside(AGENT, AGENT))
    assert (given, _mode(path)) == ([], closed)


@pytest.mark.parametrize('what', ['folder', 'program'])
@pytest.mark.parametrize(
    ('owner', 'group', 'mode'),
    [(0, 1000, 0o775), (503, 1000, 0o775), (503, 0, 0o775), (0, 0, 0o777), (503, 503, 0o777)],
)
def test_setup_refuses_what_others_may_write_to(
    image: tuple[Path, dict],
    given: list[tuple],
    groups: dict[Path, int],
    owner: int,
    group: int,
    mode: int,
    what: str,
) -> None:
    base, owners = image
    path = base / 'usr' / 'bin' / ('date' if what == 'program' else '')
    _set_mode(path, mode)
    owners[path], groups[path] = owner, group
    with pytest.raises(UnsealedError, match=re.escape(f'{path} is owned by uid {owner} with mode')):
        check([str(base / 'usr' / 'bin')], fix=_give_to_root_beside(AGENT, AGENT))
    assert (given, _mode(path)) == ([], mode)


@pytest.mark.parametrize('what', ['folder', 'program'])
@pytest.mark.parametrize('mode', [0o700, 0o750, 0o744, 0o711, 0o654])
def test_setup_refuses_what_only_its_owner_or_group_can_use(
    image: tuple[Path, dict], given: list[tuple], mode: int, what: str
) -> None:
    """A task may start such a program as the account of its service. Were it root's, only root
    could."""
    base, owners = image
    bin_ = base / 'usr' / 'bin'
    path = bin_ if what == 'folder' else bin_ / 'date'
    _set_mode(path, mode)
    owners[path] = 503
    with pytest.raises(UnsealedError, match=re.escape(f'{path} is owned by uid 503 with mode')):
        check([str(bin_)], fix=_give_to_root_beside(AGENT, AGENT))
    assert (given, _mode(path)) == ([], mode)


@pytest.mark.parametrize(('owner', 'mode'), [(1, 0o4755), (1, 0o2755), (0, 0o4775)])
def test_setup_refuses_a_program_with_its_owners_rights(
    image: tuple[Path, dict], given: list[tuple], groups: dict[Path, int], owner: int, mode: int
) -> None:
    """Such as ``at``, which wouldn't work without them."""
    base, owners = image
    at = base / 'usr' / 'bin' / 'date'
    _set_mode(at, mode)
    owners[at], groups[at] = owner, owner
    with pytest.raises(UnsealedError, match=re.escape(f'{at} is owned by uid {owner} with mode')):
        check([str(at.parent)], fix=_give_to_root_beside(AGENT, AGENT))
    assert (given, _mode(at)) == ([], mode)


@pytest.mark.parametrize(
    ('gid', 'listed'), [(0, []), (AGENT, [0])], ids=['its own group', 'one more group']
)
def test_setup_leaves_an_agent_in_roots_group_its_right(
    image: tuple[Path, dict],
    groups: dict[Path, int],
    monkeypatch: pytest.MonkeyPatch,
    gid: int,
    listed: list[int],
) -> None:
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: SimpleNamespace(pw_name=f'user{uid}'))
    monkeypatch.setattr(
        os, 'getgrouplist', lambda name, own: [own, *listed] if name == f'user{AGENT}' else [own]
    )
    date = image[0] / 'usr' / 'bin' / 'date'
    _set_mode(date, 0o775)
    groups[date] = 0
    cure = f'{date} can be changed by root.s group, .*: RUN chmod -R g-w {date}$'
    with pytest.raises(UnsealedError, match=cure):
        check([str(date.parent)], fix=_give_to_root_beside(AGENT, gid))
    assert _mode(date) == 0o775


@pytest.mark.parametrize(
    ('owner', 'mode', 'why'),
    [
        (AGENT, 0o755, 'date belongs to the agent'),
        (0, 0o775, "date can be changed by root's group"),
    ],
)
def test_the_script_is_told_the_agents_uid_and_gid(
    image: tuple[Path, dict],
    groups: dict[Path, int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    owner: int,
    mode: int,
    why: str,
) -> None:
    """Before the folders, as the setup sends them."""
    base, owners = image
    date = base / 'usr' / 'bin' / 'date'
    _set_mode(date, mode)
    owners[date], groups[date] = owner, 0
    with monkeypatch.context() as patched:
        patched.setattr(os, 'lstat', sealed_path.lstat)
        patched.setattr(sys, 'argv', ['-c', '--agent', str(AGENT), '0', str(date.parent)])
        with pytest.raises(SystemExit) as ended:
            exec(compile(_SEALED_PATH_CHECK, '<setup>', 'exec'), {'__name__': '__main__'})
    assert ended.value.code == 1 and why in capsys.readouterr().out


def test_setup_leaves_the_agent_what_it_owns(image: tuple[Path, dict], given: list[tuple]) -> None:
    """Its work directory, say, that a link on the PATH leads into."""
    base, owners = image
    tool = base / 'my app' / 'tool'
    tool.parent.mkdir(mode=0o755)
    tool.write_text('#!/bin/sh\n')
    owners.update({tool.parent: AGENT, tool: AGENT})
    (base / 'usr' / 'bin' / 'tool').symlink_to(tool)
    says = f'{tool.parent} belongs to the agent. If it is not in the work directory, give it to '
    with pytest.raises(UnsealedError, match=re.escape(says)) as refused:
        check([str(base / 'usr' / 'bin')], fix=_give_to_root_beside(AGENT, AGENT))
    assert str(refused.value).endswith(f": RUN chown -R 0:0 '{tool.parent}'") and given == []
