"""How a program in a sandbox starts as another user without privileges: each capability of the
kernel by its number, the same words in every place, and a setup that tries them out."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxError
from deepgym.harbor import export_environment
from deepgym.harbor.task import HarborArtifact
from deepgym.image_python import ImagePython
from deepgym.registry import load_environment
from deepgym.sandboxes.setpriv import READ_CAPS, drop_to, must_start
from deepgym.session import _ENTERS, SandboxBackend
from tests.harbor_folder_support import FOLDER, graded
from tests.test_harbor_collect import WORKS, hooks, left
from tests.test_sandboxes import _DAYTONA_USERS, _USERS, FakeSandbox, _verifier_run, started

KERNEL = '/proc/sys/kernel/cap_last_cap'
STARTS = ImagePython().start('agent')
ALL_41 = ','.join(f'-cap_{number}' for number in range(41))


def says(tmp_path: Path, last: str | None) -> str:
    """READ_CAPS on a kernel that says *last* of its last capability, or nothing at all."""
    told = tmp_path / 'cap_last_cap'
    if last is not None:
        told.write_text(last)
    return READ_CAPS.replace(KERNEL, shlex.quote(str(told)))


def shell(
    script: str, name: str = 'sh', path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run *script* with the programs of this machine, or with only those in the folder *path*."""
    env = {**os.environ, 'PATH': str(path)} if path else None
    start = [shutil.which(name) or name, '-euc', script]
    return subprocess.run(start, capture_output=True, text=True, timeout=60, env=env)


# ---------------------------------------------------------------------------
# The words
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('name', ['sh', 'bash'])
@pytest.mark.parametrize(('last', 'count'), [('0', 1), ('9', 10), ('40\n', 41), ('63\n', 64)])
def test_every_capability_of_the_kernel_is_named(
    tmp_path: Path, name: str, last: str, count: int
) -> None:
    # The setup needs cut for its users too. An image may lack any other program, such as cat.
    (tmp_path / 'bin').mkdir()
    (tmp_path / 'bin' / 'cut').symlink_to(shutil.which('cut') or '')
    ran = shell(f'{says(tmp_path, last)}echo "$no_caps"', name, tmp_path / 'bin')
    assert ran.stdout.strip().split(',') == [f'-cap_{number}' for number in range(count)]


@pytest.mark.parametrize('name', ['sh', 'bash'])
@pytest.mark.parametrize('last', [None, ''], ids=['no file', 'an empty one'])
def test_a_kernel_without_the_number_leaves_it_to_setpriv(
    tmp_path: Path, name: str, last: str | None
) -> None:
    ran = shell(f'{says(tmp_path, last)}echo "$no_caps"', name)
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, '-all\n', '')


@pytest.mark.parametrize('name', ['sh', 'bash'])
@pytest.mark.parametrize('last', ['-1', '40x', '4 0', '4\n0', '040', 'none; echo $(id)'])
def test_a_kernel_that_tells_no_plain_number_is_refused(
    tmp_path: Path, name: str, last: str
) -> None:
    ran = shell(f'{says(tmp_path, last)}echo "$no_caps"', name)
    assert ran.returncode == 1
    assert ran.stdout == f'The kernel does not tell its last capability: {last}\n'


def test_a_drop_locks_the_program_down_unless_it_needs_sudo() -> None:
    start = ['/bin/setpriv', '--reuid=5', '--regid=6', '--clear-groups', '--inh-caps=-cap_0,-cap_1']
    assert drop_to('/bin/setpriv', '5', '6', '-cap_0,-cap_1') == [
        *start, '--bounding-set=-cap_0,-cap_1', '--no-new-privs', '--',
    ]  # fmt: skip
    assert drop_to('/bin/setpriv', '5', '6', '-cap_0,-cap_1', allow_sudo=True) == [*start, '--']


def test_a_command_that_does_not_start_is_told_in_its_own_words() -> None:
    refused = shell(must_start('agent', "sh -c 'echo too old >&2; exit 127'") + 'echo went on')
    assert (refused.returncode, refused.stdout) == (1, 'The agent cannot work here: too old\n')
    warned = shell(must_start('agent', "sh -c 'echo sudo: warns >&2'") + 'echo went on')
    assert (warned.returncode, warned.stdout, warned.stderr) == (0, 'went on\n', '')


@pytest.mark.skipif(sys.platform != 'linux', reason='needs a Linux kernel')
def test_a_program_started_so_has_no_privilege_left() -> None:
    needed = shutil.which('setpriv') and shutil.which('sudo')
    if not needed or subprocess.run(['sudo', '-n', 'true'], capture_output=True).returncode:
        pytest.skip('needs setpriv and passwordless sudo, as CI has')
    no_caps = shell(f'{READ_CAPS}echo "$no_caps"').stdout.strip()
    held = {}
    for allow_sudo in (False, True):
        drop = drop_to('setpriv', '65534', '65534', no_caps, allow_sudo=allow_sudo)
        ran = subprocess.run(
            # What a sandbox's root may hand down: every capability, inheritable and ambient.
            ['sudo', '-n', 'setpriv', '--inh-caps=+chown', '--ambient-caps=+chown', '--', *drop,
             'cat', '/proc/self/status'],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        held[allow_sudo] = dict(line.split(':\t') for line in ran.stdout.splitlines())
    none = '0' * 16
    for status in held.values():
        assert {status[name] for name in ('CapInh', 'CapPrm', 'CapEff', 'CapAmb')} == {none}
    assert (held[False]['CapBnd'], held[False]['NoNewPrivs']) == (none, '1')
    assert held[True]['CapBnd'] != none and held[True]['NoNewPrivs'] == '0'


# ---------------------------------------------------------------------------
# A session's setup
# ---------------------------------------------------------------------------


def proofs(box: FakeSandbox) -> list[tuple[str, str]]:
    """Each user and command that the setup of *box* tries, in their order."""
    [script] = [shlex.split(c)[-1] for c in box.commands if 'cannot work here: ' in c]
    tried = r'^said=\$\((.*) 2>&1\) \|\| \{ echo "The (.*) cannot work here: '
    return [(user, command) for command, user in re.findall(tried, script, re.MULTILINE)]


@pytest.mark.parametrize('blocked', [True, False], ids=['offline sandbox', 'own namespaces'])
@pytest.mark.parametrize('users', [_USERS, _DAYTONA_USERS], ids=['no sudo', 'sudo'])
def test_the_setup_starts_a_program_as_agent_and_verifier_before_the_agent_does(
    users: tuple[str, str], blocked: bool
) -> None:
    box = FakeSandbox(network_blocked=blocked, answers=[users])
    backend = SandboxBackend(box)
    # Nothing as the user for code that a verifier loads: with sudo in the image, Docker blocks it.
    found = proofs(box)
    *enters, (first, agent), (second, verifier) = found if blocked else found[:-1]
    assert (first, second) == ('agent', 'verifier')
    agent, verifier = agent.removesuffix(STARTS), verifier.removesuffix(STARTS)
    commands = agent
    if blocked:  # It starts in its folder, where the shell of root is.
        assert enters == []
    else:  # Each of its commands enters the folder by the path, and can find another python3.
        [(user, command)], (last, inside) = enters, found[-1]
        assert user == last == 'agent' and command.startswith(agent)
        assert shlex.split(command)[-5:] == [_ENTERS, 'bash', '/tmp/deepgym', '/', '/tmp']
        commands = inside.removesuffix(STARTS)
        assert commands == f'{agent}/usr/bin/env --chdir=/tmp/deepgym '
    # All that a run starts is started in a way that was tried.
    backend.exec('true', 5)
    assert started(box.commands[-1]).startswith(f'{commands}/usr/bin/env -- ')
    backend.exec_input('python3 -I runner.py', '{}', 5)
    assert shlex.split(box.commands[-1])[-1].startswith(f'{commands}python3 -I runner.py ')
    backend.write_file('answer.txt', b'yes')
    direct = agent.removeprefix(backend._offline)
    assert shlex.split(box.commands[-1])[-1].startswith(f'{direct}python3 -I ')
    backend.verify('print(1)', timeout=5)
    assert f'{{ {verifier}python3 -I ' in shlex.split(_verifier_run(box))[-1]
    assert ('--no-new-privs' in verifier) is (users is _USERS)  # else it needs sudo itself


def test_an_agent_without_a_namespace_starts_python3_in_one_way_only() -> None:
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    SandboxBackend(box, by_path=True)
    (_, enters), *starts = proofs(box)
    assert _ENTERS in shlex.split(enters)
    assert [user for user, _ in starts] == ['agent', 'verifier']


@pytest.mark.parametrize(
    ('given', 'uid'),
    [({'own_workdir': False}, 997), ({'vm_user': 'root', 'by_path': True}, 0)],
    ids=['a grader that gets single files', "an agent of the image's own"],
)
def test_who_needs_no_path_to_the_work_directory_is_not_asked_for_it(
    given: dict[str, object], uid: int
) -> None:
    box = FakeSandbox(network_blocked=False, answers=[_USERS])
    SandboxBackend(box, **given)
    [agent] = [command for user, command in proofs(box) if user == 'agent']
    assert agent.endswith(f' -- {STARTS}')
    assert '--chdir' not in agent and f'--reuid={uid} ' in agent


OWN_GRADER = {'verifier_environment_mode': 'separate', 'verifier_docker_image': 'grader'}


def outputs(*sources: str) -> dict[str, object]:
    return {'artifacts': tuple(HarborArtifact(source=source) for source in sources)}


@pytest.mark.parametrize(
    ('update', 'asked'),
    [
        ({}, [True, True]),
        (outputs('/tmp/answer.txt', 'answer.txt'), [True, False]),
        (outputs('/srv'), [True, False]),
        (OWN_GRADER, [True, False]),
        # Below a closed folder it can work by relative paths, and a hook can copy what it leaves.
        (outputs('/tmp/answer.txt'), [False, False]),
        (outputs(f'{FOLDER}/answer.txt'), [False, False]),
        (hooks({'command': 'x', 'user': 'root'}, **outputs('/out/answer.txt')), [False, False]),
    ],
    ids=['all', 'one of two', 'what holds it', 'all as one output', 'in tmp', 'in logs', 'a hook'],
)
def test_the_agent_has_to_enter_its_folder_only_if_files_are_taken_from_it(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, update: dict[str, object], asked: list[bool]
) -> None:
    box = left(WORKS)
    _, grader = graded(local_dg, monkeypatch, box, {'workdir': '/srv/dev/app', **update})
    tried = [[shlex.split(command) for _, command in proofs(one)] for one in (box, grader)]
    assert [any(_ENTERS in words for words in commands) for commands in tried] == asked


@pytest.mark.skipif(os.geteuid() == 0, reason='no folder is closed to root')
def test_a_closed_folder_above_the_work_directory_is_named_with_the_cure(tmp_path: Path) -> None:
    home, work = tmp_path / 'home', tmp_path / 'home' / 'dev' / 'project'
    work.mkdir(parents=True)
    above = map(str, reversed(work.parents))
    enters = must_start('agent', shlex.join(['bash', '-c', _ENTERS, 'bash', str(work), *above]))
    assert shell(enters).returncode == 0
    # Only the work directory itself is closed. It is the agent's own, who can open it.
    work.chmod(0o600)
    assert shell(enters).returncode == 0
    home.chmod(0o600)
    try:
        refused = shell(enters)
    finally:
        home.chmod(0o755)
        work.chmod(0o755)
    words, cure = refused.stdout.splitlines()
    assert refused.returncode == 1 and words.startswith('The agent cannot work here: bash: ')
    assert words.endswith(f'cd: {work}: Permission denied')
    assert cure == f'{home} is closed to it. Open it in the image: RUN chmod o+x {home}'


@pytest.mark.parametrize(
    ('unable', 'said'),
    [
        (997, 'The agent cannot work here: too old\n'),
        (996, 'The verifier cannot work here: too old\n'),
        (995, 'both start\n'),
    ],
)
def test_a_user_who_can_start_nothing_refuses_the_sandbox(
    tmp_path: Path, unable: int, said: str
) -> None:
    box = FakeSandbox(network_blocked=True, answers=[_DAYTONA_USERS])
    SandboxBackend(box, by_path=True)
    script = ''.join(must_start(user, command) for user, command in proofs(box))
    # A setpriv that runs what it is given, but not as the user *unable*.
    setpriv = tmp_path / 'setpriv'
    setpriv.write_text(
        f'#!/bin/sh\ncase "$1" in --reuid={unable}) echo too old >&2; exit 1 ;; esac\n'
        'while [ "$1" != -- ]; do shift; done; shift; exec "$@"\n'
    )
    setpriv.chmod(0o755)
    script = script.replace('/usr/bin/setpriv', str(setpriv))
    script = script.replace('bash /tmp/deepgym ', 'bash / ')  # a work directory that is there
    assert shell(f'{script}echo both start').stdout == said


def test_a_refused_sandbox_says_why() -> None:
    said = 'The agent cannot work here: too old\n'
    box = FakeSandbox(network_blocked=True, answers=[_USERS])
    box.answers = [('cannot work here', said), *box.answers]
    with pytest.raises(SandboxError, match=f'Refusing the sandbox: {said}'):
        SandboxBackend(box)
    assert box.deleted


# ---------------------------------------------------------------------------
# The other places with the same words
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('no_caps', [ALL_41, '-all'], ids=['numbers', 'the word'])
def test_the_sudo_rule_allows_the_solvers_prefix_word_for_word(
    tmp_path: Path, no_caps: str
) -> None:
    box = FakeSandbox(network_blocked=True, answers=[_DAYTONA_USERS])
    SandboxBackend(box)
    lines = shlex.split(box.commands[0])[-1].splitlines()
    first = next(number for number, line in enumerate(lines) if line.startswith('  caps='))
    last = next(number for number, line in enumerate(lines) if line.endswith('> "$rule"'))
    given = f'no_caps={no_caps}; solver_uid=995; solver_gid=985; rule={tmp_path}/rule\n'
    finds = 'command() { echo /usr/bin/setpriv; }\n'  # stands in for `command -v setpriv`
    made = shell(finds + given + '\n'.join(lines[first : last + 1]), path=tmp_path)  # no sed
    assert made.returncode == 0, made.stderr
    rule = (tmp_path / 'rule').read_text()
    allowed = f'{shlex.join(drop_to("/usr/bin/setpriv", "995", "985", no_caps))} *'
    # A comma ends a command there unless a backslash is in front of it.
    assert rule == f'dgverifier ALL=(root) NOPASSWD: {allowed}\n'.replace(',', '\\,')
    if reader := shutil.which('cvtsudoers'):
        read = subprocess.run([reader, '-f', 'json', str(tmp_path / 'rule')], capture_output=True)
        [users] = json.loads(read.stdout)['User_Specs']
        assert users['Cmnd_Specs'][0]['Commands'] == [{'command': allowed}]


def test_an_exported_task_starts_the_solver_so_too(tmp_path: Path) -> None:
    tests = export_environment(load_environment('coin_change'), tmp_path) / 'tests'
    drop = drop_to('setpriv', 'dgsolver', 'dgsolver', ALL_41)
    known = says(tmp_path, '40')
    judge = (tests / 'judge.sh').read_text().replace(READ_CAPS, known)
    judge = judge[: judge.index('\nexec ')] + '\necho "$DEEPGYM_ISOLATION"'
    assert json.loads(shell(judge, 'bash').stdout)['prefix'] == drop
    script = (tests / 'test.sh').read_text()
    [kills] = [line for line in script.splitlines() if 'kill -9 -1' in line]
    assert script.index(READ_CAPS) < script.index(kills)
    words = shell(f'{known}setpriv() {{ printf "%s\\n" setpriv "$@"; }}\n{kills}', 'bash').stdout
    assert words.splitlines() == [*drop, 'sh', '-c', 'kill -9 -1']
