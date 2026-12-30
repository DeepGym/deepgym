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
FOUND = '{"folders": ["/root/.local/bin"], "closed": ["/root"], "needs": {}}'
LINE = remark(FOUND)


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
    assert not found.pop('needs', {})
    short = {key: [str(Path(p).relative_to(base)) for p in paths] for key, paths in found.items()}
    return short.get('folders', []), short.get('closed', [])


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


PACKAGES = [
    ('cargo', 'RUSTUP_HOME', '.rustup', 'toolchains'),
    ('cargo', 'CARGO_HOME', '.cargo', 'registry/cache'),
    ('cargo', 'CARGO_HOME', '.cargo', 'git/db'),
    ('go', 'GOMODCACHE', 'go/pkg/mod', 'cache/download'),
    ('corepack', 'COREPACK_HOME', '.cache/node/corepack', ''),
]
"""A program, its variable, the place in a home, and what is there with the first package."""


@pytest.mark.parametrize(('name', 'variable', 'there', 'first'), PACKAGES)
def test_packages_that_an_open_program_does_not_find(
    image: Path, name: str, variable: str, there: str, first: str
) -> None:
    """It looks for them in the home of who runs it. To open root's is not enough."""
    home, on_path = image / 'root', str(program(image / 'usr' / 'bin' / name).parent)
    place = str(home / there)
    assert out_of_reach(*ACCOUNT, on_path, HOME=str(home)) == {}
    (home / there / first).mkdir(parents=True)
    found = out_of_reach(*ACCOUNT, on_path, HOME=str(home))
    assert found == {'folders': [place], 'closed': [str(home)], 'needs': {variable: place}}
    named = {'HOME': str(home), variable: place}
    assert out_of_reach(*ACCOUNT, on_path, **named) == {**found, 'needs': {}}
    home.chmod(0o711)
    assert out_of_reach(*ACCOUNT, on_path, HOME=str(home)) == {**found, 'closed': []}
    assert out_of_reach(*ACCOUNT, on_path, **named) == {}


@pytest.mark.parametrize('case', ['no go', 'no module', 'closed itself', 'another place'])
def test_nothing_is_said_of_modules_that_no_agent_needs(image: Path, case: str) -> None:
    home, env = image / 'root', {}
    if case != 'no go':
        program(image / 'usr' / 'bin' / 'go')
    # Go makes the file cache/lock with each build, and cache/download with the first module.
    modules = program(home / 'go' / 'pkg' / 'mod' / 'cache' / 'lock').parent / 'download'
    if case != 'no module':
        modules.mkdir(mode=0o700 if case == 'closed itself' else 0o755)
    if case == 'another place':
        env = {'GOPATH': str(image / 'go')}
    assert out_of_reach(*ACCOUNT, str(image / 'usr' / 'bin'), HOME=str(home), **env) == {}


def test_the_images_own_gopath_leads_to_its_modules(image: Path) -> None:
    program(image / 'usr' / 'bin' / 'go')
    (image / 'srv' / 'go' / 'pkg' / 'mod' / 'cache' / 'download').mkdir(parents=True)
    (image / 'srv').chmod(0o700)
    found = out_of_reach(*ACCOUNT, str(image / 'usr' / 'bin'), GOPATH=f'{image}/srv/go:/more')
    place = f'{image}/srv/go/pkg/mod'
    assert found == {'folders': [place], 'closed': [f'{image}/srv'], 'needs': {}}


@pytest.mark.parametrize('linked', [False, True], ids=['on PATH', 'behind a link'])
def test_a_rust_project_gets_all_that_it_needs(image: Path, linked: bool) -> None:
    """The home is that of the program, as in an image that was made for another user than root."""
    home = image / 'home' / 'dev'
    cargo = program(home / '.cargo' / 'bin' / 'rustup').parent
    (cargo / 'cargo').symlink_to('rustup')
    (image / 'usr' / 'bin' / 'cargo').symlink_to(cargo / 'cargo')
    for owner in (home, image / 'root'):
        (owner / '.rustup' / 'toolchains').mkdir(parents=True)
        (owner / '.cargo' / 'registry' / 'cache').mkdir(parents=True)
    home.chmod(0o750)
    on_path = str(image / 'usr' / 'bin' if linked else cargo)
    assert remark(json.dumps(out_of_reach(*ACCOUNT, on_path, HOME=f'{image}/root'))) == (
        f'{closed_path.REMARK}{cargo}, {home}/.rustup, {home}/.cargo. If the task needs them, add '
        f'`RUN chmod o+x {home}` and `ENV RUSTUP_HOME={home}/.rustup CARGO_HOME={home}/.cargo` '
        f"to the image's Dockerfile. The agent can then also open other files in {home} whose "
        f'mode allows it.'
    )


def test_an_open_home_needs_no_way_in(image: Path) -> None:
    """The agent finds this cargo, and cargo looks for its toolchain in the agent's home."""
    cargo = program(image / 'home' / 'dev' / '.cargo' / 'bin' / 'cargo')
    place = cargo.parents[2] / '.rustup'
    (place / 'toolchains').mkdir(parents=True)
    found = out_of_reach(*ACCOUNT, str(cargo.parent), HOME=f'{image}/root')
    needs = f"If the task needs them, add `ENV RUSTUP_HOME={place}` to the image's Dockerfile."
    assert remark(json.dumps(found)) == f'{closed_path.REMARK}{place}. {needs}'


def test_the_line_works_in_a_dockerfile_whatever_a_folder_is_called() -> None:
    tools = '/root/my tools'
    found = {'folders': [tools], 'closed': ['/root', tools], 'needs': {'CARGO_HOME': tools}}
    line = remark(json.dumps(found))
    assert f" add `RUN chmod o+x /root '{tools}'` and `ENV CARGO_HOME='{tools}'` to " in line


def test_the_line_can_be_stored_whatever_a_folder_is_called() -> None:
    found = {'folders': ['/root/\udcff'], 'closed': ['/root'], 'needs': {}}
    assert '/root/?. If' in remark(json.dumps(found))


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
    assert found['folders'] == [str(folder)] and str(home) in found['closed']
    line = remark(printed[99_997])
    assert f'{closed_path.REMARK}{folder}. ' in line and line.count('\n') == 0
    assert f' add `RUN chmod o+x {" ".join(found["closed"])}` to ' in line


# ---------------------------------------------------------------------------
# Who gets to read it
# ---------------------------------------------------------------------------


def finds(box: FakeSandbox) -> FakeSandbox:
    """*box*, in whose image the setup finds a closed folder."""
    box.answers.insert(0, (_SEALED_NEEDLE, f'{sealed_path.SEALED}\n{FOUND}\n'))
    return box


def test_the_setup_looks_with_the_agents_account_and_the_images_path() -> None:
    """It hands over the variables that say where packages are, and no other: one can be a key."""
    env = 'HOME=/root', 'GOPATH=/my go', 'GOMODCACHE=', 'CARGO_HOME=/crates', 'KEY=1'
    image = ('/usr/bin/env -0', '\0'.join([*env, 'PATH=/root/.local/bin:/usr/bin', '']))
    box = FakeSandbox(network_blocked=True, answers=[_USERS, image])
    SandboxBackend(box)
    script = shlex.split(box.commands[-1])[-1]
    given = "997 997 /root/.local/bin:/usr/bin HOME=/root 'GOPATH=/my go' CARGO_HOME=/crates"
    assert script.endswith(f' {given} 2>/dev/null || :; }}')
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
    assert 'uv: not found' in repr(seen) and '/root/.local/bin' not in repr(seen)
    assert '/root/.local/bin' not in session.trajectory.model_dump_json()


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
