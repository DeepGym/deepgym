"""What DeepGym says on a machine where no local sandbox works: that bwrap is missing, or what
stops it, and the way out."""

import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.bwrap_help import BWRAP_PROBE, LINUX_GUIDE, bwrap_help
from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.judge import local_isolation, local_isolation_kind
from deepgym.qa.mutants import mutation_runner

DENIED = 'bwrap: setting up uid map: Permission denied'
"""What bwrap says on Ubuntu 24.04 while AppArmor stops it."""

NOT_PERMITTED = 'bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted'
TOO_OLD = 'bwrap: Unknown option --unshare-all'

INSTALL = (
    'Install bubblewrap (on Debian and Ubuntu: sudo apt update && sudo apt install bubblewrap; on '
    'Fedora and Arch the package has the same name)'
)
STOPPED = (
    f'bwrap is installed, but AppArmor stops it ({DENIED}). Give it an AppArmor profile '
    f'({LINUX_GUIDE})'
)
BROKEN = f'bwrap is installed, but it does not start ({DENIED}). Make it work ({LINUX_GUIDE})'

Machine = Callable[[str | None, str | None], None]


@pytest.fixture(name='machine')
def machine_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Machine]:
    """Turn this machine into one without sandbox-exec, whose bwrap fails with the words given, or
    that has none, and whose AppArmor limit on user namespaces reads as given, or is not there."""
    programs, limit = tmp_path / 'bin', tmp_path / 'limit'
    programs.mkdir()
    monkeypatch.setenv('PATH', str(programs))
    monkeypatch.setattr('deepgym.bwrap_help._APPARMOR_LIMIT', limit)
    monkeypatch.delenv('DEEPGYM_ALLOW_UNSANDBOXED', raising=False)

    def set_up(bwrap_says: str | None, apparmor: str | None) -> None:
        if bwrap_says is not None:
            (programs / 'bwrap').write_text(f'#!/bin/sh\necho "{bwrap_says}" >&2\nexit 1\n')
            (programs / 'bwrap').chmod(0o755)
        if apparmor is not None:
            limit.write_text(apparmor)

    local_isolation_kind.cache_clear()
    bwrap_help.cache_clear()
    yield set_up
    local_isolation_kind.cache_clear()
    bwrap_help.cache_clear()


@pytest.mark.parametrize(
    ('bwrap_says', 'apparmor', 'expected'),
    [
        (None, None, INSTALL),
        (None, '1\n', INSTALL),
        (DENIED, '1\n', STOPPED),
        (NOT_PERMITTED, '1\n', STOPPED.replace(DENIED, NOT_PERMITTED)),
        # The limit is on, but something else is wrong with this bwrap.
        (TOO_OLD, '1\n', BROKEN.replace(DENIED, TOO_OLD)),
        (DENIED, '0\n', BROKEN),
        (DENIED, None, BROKEN),
    ],
)
def test_the_help_tells_a_missing_bwrap_from_one_that_is_stopped(
    bwrap_says: str | None, apparmor: str | None, expected: str, machine: Machine
) -> None:
    machine(bwrap_says, apparmor)

    assert local_isolation_kind() == 'none'
    assert bwrap_help() == expected


def test_what_cannot_be_read_ends_nothing(tmp_path: Path, machine: Machine) -> None:
    machine('', None)
    bwrap = tmp_path / 'bin' / 'bwrap'
    bwrap.write_bytes(b'#!/bin/sh\necho "bwrap: \xff denied" >&2\nexit 1\n')
    (tmp_path / 'limit').mkdir()  # in place of a switch that this user may not read

    assert bwrap_help() == BROKEN.replace(DENIED, 'bwrap: \ufffd denied')


def test_a_bwrap_that_cannot_be_run_at_all_gets_the_help_too(
    tmp_path: Path, machine: Machine
) -> None:
    machine('', None)
    (tmp_path / 'bin' / 'bwrap').write_text('no program')

    assert local_isolation_kind() == 'none'
    assert bwrap_help().startswith('bwrap is installed, but it does not start ([Errno 8] Exec')


def test_a_bwrap_that_gets_no_proc_does_not_work(tmp_path: Path, machine: Machine) -> None:
    """In some containers it starts, but every run asks for one: each answer failed there, and each
    command of the agent that builds. The limit there is that of the machine around it."""
    machine('', '1\n')
    refused = "bwrap: Can't mount proc on /proc: Operation not permitted"
    (tmp_path / 'bin' / 'bwrap').write_text(
        f'#!/bin/sh\ncase "$*" in *"--proc /proc"*) echo "{refused}" >&2; exit 1;; esac\n'
    )

    assert local_isolation_kind() == 'none'
    assert bwrap_help() == BROKEN.replace(DENIED, refused)


@pytest.mark.parametrize('bwrap_says', [None, DENIED])
def test_a_run_the_model_probe_and_the_mutation_check_all_give_the_help(
    bwrap_says: str | None,
    machine: Machine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    machine(bwrap_says, '1\n')
    probe = ['deepgym', 'qa', 'reverse_string', '--model', 'm', '--allow-local-exec']
    monkeypatch.setattr(sys, 'argv', probe)

    with pytest.raises(SandboxError) as run:
        local_isolation([])
    with pytest.raises(SystemExit):
        main()
    mutants = mutation_runner(DeepGym(mode='local'), 'mutants_killed')

    for message in (str(run.value), capsys.readouterr().err, mutants.details):
        assert f' {bwrap_help()}, ' in message


def test_the_guide_it_names_is_in_the_docs_and_tries_bwrap_as_deepgym_does() -> None:
    page, _, heading = LINUX_GUIDE.split('/blob/main/deepgym/')[1].partition('#')

    text = (Path(__file__).resolve().parents[1] / page).read_text(encoding='utf-8')

    headings = re.findall(r'^#+ (.+)$', text, re.MULTILINE)
    assert heading in [title.lower().replace(' ', '-') for title in headings]
    assert f'\n{" ".join(BWRAP_PROBE)}\n' in text
