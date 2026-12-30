"""The programs on an image's PATH that the agent can't reach, and the line that says so."""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import TRUSTED_PATH, ExecResult, closed_path, sealed_path
from deepgym.sandboxes.closed_path import out_of_reach, remark
from deepgym.session import SandboxBackend, Session
from tests.harbor_folder_support import failing, graded
from tests.test_harbor_collect import left
from tests.test_sandboxes import _SEALED_NEEDLE, _USERS, FakeSandbox

ACCOUNT = 99_997, 99_997
"""Neither the owner of the files that a test makes, nor of their group."""
FOUND = '{"programs": ["/root/.local/bin"], "closed": ["/root"], "rustup": []}'
LINE = remark(FOUND, {})


# ---------------------------------------------------------------------------
# What the look finds
# ---------------------------------------------------------------------------


@pytest.fixture()
def image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An image with a program in /usr/bin and three in the closed home of root. What is above it
    on this machine is open."""
    base, looked = tmp_path.resolve(), closed_path._lets_in
    monkeypatch.setattr(
        closed_path,
        '_lets_in',
        lambda path, uid, gid: base not in Path(path).parents or looked(path, uid, gid),
    )
    for name in ('usr/bin/date', 'root/.local/bin/uv', 'root/.local/bin/uvx', 'root/.bun/bin/bun'):
        program(base / name)
    (base / 'root').chmod(0o700)
    return base


def program(path: Path, mode: int = 0o755) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\n')
    path.chmod(mode)
    return path


def looked(base: Path, *folders: str) -> tuple[list[str], list[str]]:
    """What is out of reach on a PATH of these folders of the image: the folders with programs, and
    the closed ones."""
    path = ':'.join(str(base / folder) if folder else '' for folder in folders)
    found = out_of_reach(*ACCOUNT, path)
    assert found.get('rustup', []) == []
    short = {key: [str(Path(p).relative_to(base)) for p in paths] for key, paths in found.items()}
    return short.get('programs', []), short.get('closed', [])


def test_folders_of_path_in_a_closed_home_are_found(image: Path) -> None:
    on_path = 'root/.local/bin', 'root/.bun/bin', 'usr/bin'
    assert looked(image, *on_path) == (['root/.local/bin', 'root/.bun/bin'], ['root'])
    (image / 'root').chmod(0o711)  # what the line tells one to do
    assert looked(image, *on_path) == ([], [])


def test_each_closed_folder_on_the_way_is_found(image: Path) -> None:
    (image / 'root' / '.local' / 'bin').chmod(0o700)
    assert looked(image, 'root/.local/bin') == (['root/.local/bin'], ['root', 'root/.local/bin'])
    (image / 'root').chmod(0o711)
    assert looked(image, 'root/.local/bin') == (['root/.local/bin'], ['root/.local/bin'])
    (image / 'root' / '.local' / 'bin').chmod(0o711)
    assert looked(image, 'root/.local/bin') == ([], [])


@pytest.mark.parametrize('hops', [1, 2], ids=['a link', 'a link to a link'])
def test_a_link_into_a_closed_folder_is_found(image: Path, hops: int) -> None:
    """A venv that uv made has such a python: the folder on PATH is open, what it leads to isn't."""
    link = image / 'usr' / 'bin' / 'uv'
    if hops == 2:
        (image / 'opt').mkdir()
        (image / 'opt' / 'uv').symlink_to('../root/.local/bin/uv')
        link.symlink_to('/' / image / 'opt' / 'uv')
    else:
        link.symlink_to(image / 'root' / '.local' / 'bin' / 'uv')
    assert looked(image, 'usr/bin') == (['root/.local/bin'], ['root'])


def test_a_link_through_a_closed_folder_to_an_open_one_is_found(image: Path) -> None:
    (image / 'root' / 'link').symlink_to(image / 'usr' / 'bin' / 'date')
    (image / 'usr' / 'bin' / 'today').symlink_to(image / 'root' / 'link')
    assert looked(image, 'usr/bin') == (['usr/bin'], ['root'])


@pytest.mark.parametrize('case', ['missing', 'empty', 'no program', 'closed itself', 'no folder'])
def test_nothing_is_said_where_no_program_is_out_of_reach(image: Path, case: str) -> None:
    folder = image / 'root' / 'tools'
    if case != 'missing':
        folder.mkdir()
    if case == 'no program':
        program(folder / 'readme.txt', 0o644)
    elif case == 'closed itself':  # its own mode keeps others out, as the image wants it
        program(folder / 'admin', 0o700)
    folders = ['', 'usr/bin/date'] if case == 'no folder' else ['root/tools']
    assert looked(image, *folders, 'usr/bin') == ([], [])


def test_what_the_agent_owns_is_open_to_it(image: Path) -> None:
    owner = os.stat(image / 'root')
    folder = str(image / 'root' / '.local' / 'bin')
    assert out_of_reach(owner.st_uid, 99_997, folder) == {}
    assert out_of_reach(99_997, owner.st_gid, folder)['closed'] == [str(image / 'root')]
    (image / 'root').chmod(0o710)
    assert out_of_reach(99_997, owner.st_gid, folder) == {}


def test_a_loop_of_links_is_passed_over(image: Path) -> None:
    (image / 'usr' / 'bin' / 'loop').symlink_to('loop')
    assert looked(image, 'usr/bin', 'root/.bun/bin') == (['root/.bun/bin'], ['root'])


@pytest.mark.parametrize('linked', [False, True], ids=['on PATH', 'behind a link'])
def test_what_rustup_installed_needs_its_folder_too(image: Path, linked: bool) -> None:
    cargo = image / 'root' / '.cargo' / 'bin'
    program(cargo / 'rustup')
    (cargo / 'cargo').symlink_to('rustup')
    (image / 'usr' / 'bin' / 'cargo').symlink_to(cargo / 'cargo')
    on_path = str(image / 'usr' / 'bin' if linked else cargo)
    assert out_of_reach(*ACCOUNT, on_path)['rustup'] == []  # without a toolchain
    (image / 'root' / '.rustup').mkdir()
    found = out_of_reach(*ACCOUNT, on_path)
    assert found['programs'] == [str(cargo)]
    line = remark(json.dumps(found), {})
    home = f'{image}/root/.rustup'
    assert line.endswith(f'such as cargo, also needs ENV RUSTUP_HOME={home}')
    assert 'rustup installed' not in remark(json.dumps(found), {'RUSTUP_HOME': home})


def test_the_line_works_in_a_dockerfile_whatever_a_folder_is_called() -> None:
    tools = '/root/my tools'
    found = {'programs': [tools], 'closed': ['/root', tools], 'rustup': [f'{tools}/.rustup']}
    line = remark(json.dumps(found), {})
    assert f": RUN chmod o+x /root '{tools}'. " in line
    assert line.endswith(f" ENV RUSTUP_HOME='{tools}/.rustup'")


def test_the_line_can_be_stored_whatever_a_folder_is_called() -> None:
    found = {'programs': ['/root/\udcff'], 'closed': ['/root'], 'rustup': []}
    assert '/root/?. If' in remark(json.dumps(found), {})


def test_the_script_prints_what_the_line_is_made_of(tmp_path: Path) -> None:
    """As the setup runs it: ``python3 -I -S -c <source>``, without a word if all is open."""
    home = tmp_path.resolve() / 'home'
    folder = program(home / 'bin' / 'tool').parent
    home.chmod(0o700)
    source = Path(closed_path.__file__).read_text(encoding='utf-8')
    printed = {}
    for uid in (99_997, os.geteuid()):
        done = subprocess.run(
            [sys.executable, '-I', '-S', '-c', source, str(uid), '99997', f'{folder}:/nowhere'],
            capture_output=True, text=True, timeout=60, check=True,
        )  # fmt: skip
        printed[uid] = done.stdout
    assert printed[os.geteuid()] == ''
    found = json.loads(printed[99_997])
    assert found['programs'] == [str(folder)] and str(home) in found['closed']
    line = remark(printed[99_997], {})
    assert f'closed to the agent: {folder}. ' in line and line.count('\n') == 0
    assert line.endswith(f'allows it: RUN chmod o+x {" ".join(found["closed"])}')


# ---------------------------------------------------------------------------
# Who gets to read it
# ---------------------------------------------------------------------------


def finds(box: FakeSandbox) -> FakeSandbox:
    """*box*, in whose image the setup finds a closed folder."""
    box.answers.insert(0, (_SEALED_NEEDLE, f'{sealed_path.SEALED}\n{FOUND}\n'))
    return box


def test_the_setup_looks_with_the_agents_account_and_the_images_path() -> None:
    image = ('/usr/bin/env -0', 'PATH=/root/.local/bin:/usr/bin\0')
    box = FakeSandbox(network_blocked=True, answers=[_USERS, image])
    SandboxBackend(box)
    script = shlex.split(box.commands[-1])[-1]
    assert script.endswith(' 997 997 /root/.local/bin:/usr/bin 2>/dev/null || :; }')
    assert script.index(_SEALED_NEEDLE) < script.index('def out_of_reach')


def test_nothing_is_looked_for_as_the_images_own_user() -> None:
    """That agent is who the image was made for. What it owns there is left to it too."""
    account = ('getent passwd "$user"', '1000:50:/home/dev')
    box = FakeSandbox(network_blocked=True, answers=[account, _USERS])
    SandboxBackend(box, vm_user='dev')
    [setup] = [command for command in box.commands if _SEALED_NEEDLE in command]
    assert f'--agent 1000 50 {TRUSTED_PATH.split(":")[0]} ' in setup
    assert '2>/dev/null || :' not in setup


@pytest.mark.parametrize('printed', ['', 'slow disk'], ids=['nothing else', 'the verifier too'])
def test_a_session_says_it_in_its_result_and_never_to_the_model(printed: str) -> None:
    box = finds(FakeSandbox(network_blocked=True, answers=[_USERS, ('uv sync', 'uv: not found')]))
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1.0)', max_steps=1)
    with Session(env, SandboxBackend(box)) as session:
        seen = [session.start(), session.step(Action(action_type='bash', content='uv sync'))]
        others = box.exec

        def verifies(command: str, **kwargs: object) -> ExecResult:
            if not (marker := re.search('deepgym-stderr-[0-9a-f]+', command)):
                return others(command, **kwargs)
            on_stderr = base64.b64encode(printed.encode()).decode()
            return ExecResult(0, f'{{"score": 1.0, "passed": true}}\n{marker[0]} {on_stderr}')

        box.exec = verifies  # type: ignore[method-assign]
        results = [session.score(), session.score()]
    said = f'{LINE}\n{printed}' if printed else LINE
    assert [(result.score, result.stderr) for result in results] == [(1.0, said)] * 2
    assert 'uv: not found' in repr(seen) and 'closed to the agent' not in repr(seen)
    assert 'closed to the agent' not in session.trajectory.model_dump_json()


@pytest.mark.parametrize('dies', [False, True], ids=['graded', 'the sandbox dies'])
def test_a_harbor_run_says_it_first(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, dies: bool
) -> None:
    box = finds(left())
    if dies:
        failing(box, 'agent.sh', SandboxDiedError('out of memory'))
    result, _ = graded(local_dg, monkeypatch, box)
    first, *rest = result.stderr.splitlines()
    assert first == LINE and LINE not in rest
    assert result.has_verdict and result.score == (0 if dies else 1)
