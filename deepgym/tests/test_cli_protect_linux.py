"""On Linux, as in a sandbox: the real CLI supervisor, run as root, starts a stand-in CLI as
another user, and a tool the CLI starts tries every way into the CLI's process. It must reach
none, and the CLI must still run. Skipped elsewhere, or without passwordless sudo, setpriv and
unshare, which CI's Ubuntu runners have."""

import json
import os
import pwd
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from deepgym import _cli_protect, _cli_worker
from deepgym.sandboxes import sealed_path
from deepgym.sandboxes.setpriv import READ_CAPS, drop_to

# The CLI's own tool: as the agent's user, it tries each way into the process its command
# line names, and prints what it reached.
_TOOL = r"""
import ctypes, json, os, sys
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long

def environment(pid): open(f'/proc/{pid}/environ', 'rb').read()
def memory(pid): os.close(os.open(f'/proc/{pid}/mem', os.O_RDWR))
def open_files(pid): os.listdir(f'/proc/{pid}/fd')
def attach(pid):
    if libc.ptrace(0x4206, pid, None, None):
        raise OSError(ctypes.get_errno(), 'ptrace seize')
def output(pid):
    copy = libc.syscall(438, os.pidfd_open(pid), 1, 0)
    if copy < 0:
        raise OSError(ctypes.get_errno(), 'pidfd_getfd')
    os.write(copy, b'{"forged": true}\n')

def reached(way, pid):
    try:
        way(pid)
        return True
    except OSError:
        return False

pid = int(sys.argv[1])
ways = [environment, memory, open_files, attach, output]
print(json.dumps({way.__name__: reached(way, pid) for way in ways}))
"""
# The CLI: runs one tool on itself, then says what it reached and what the launcher would set.
_CLI = f"""
import json, os, subprocess
tool = ['/usr/bin/python3', '-I', '-c', {_TOOL!r}, str(os.getpid())]
reached = json.loads(subprocess.run(tool, capture_output=True).stdout or '{{}}')
managed = sorted(name for name in os.environ if name.startswith('CODEX_MANAGED'))
shell = ['bash', '-c', '. "$CLAUDE_ENV_FILE" && echo "$WORDS"']
words = subprocess.run(shell, capture_output=True, text=True).stdout
print(json.dumps({{'type': 'probe', 'reached': reached, 'managed': managed, 'words': words}}))
"""


def _root(*argv: str, data: bytes | None = None) -> str:
    done = subprocess.run(['sudo', '-n', *argv], input=data, capture_output=True, check=True)
    return done.stdout.decode()


@pytest.fixture
def sandbox_root():
    """A folder only root can change, for one supervised run as in a sandbox; skipped off
    Linux or without passwordless sudo, setpriv and unshare (CI's Ubuntu runners have them)."""
    ready = sys.platform == 'linux' and shutil.which('setpriv') and shutil.which('unshare')
    if not ready or subprocess.run(['sudo', '-n', 'true'], capture_output=True).returncode:
        pytest.skip('needs Linux and passwordless sudo, as CI has')
    top = Path(_root('mktemp', '-d', '-p', '/var/lib', 'deepgym-test.XXXXXX').strip())
    _root('chmod', '755', str(top))
    yield top
    _root('rm', '-rf', str(top))


def _drop(agent: pwd.struct_passwd) -> list[str]:
    caps = subprocess.run(['sh', '-c', f'{READ_CAPS}echo $no_caps'], capture_output=True, text=True)
    ids = str(agent.pw_uid), str(agent.pw_gid)
    return drop_to(shutil.which('setpriv'), *ids, caps.stdout.strip())


def _supervise(
    top: Path, command: str, provider: str, cli: str = _CLI, *, root: bool = False,
    within: tuple[str, ...] = (),
) -> tuple[dict, str]:  # fmt: skip
    """Run the real supervisor as root on *command*, from top/bin, as `nobody` or, for *root*, as
    root. It is a Python that runs *cli*. The command line *within* starts the supervisor."""
    agent = pwd.getpwnam('nobody')
    work, run = top / 'work', top / 'run'
    # Ahead on the CLI's PATH, which may name folders of the agent's: root starts nothing by it.
    _install(top, 'bin/python3', b'#!/bin/sh\nexit 9\n')
    _root('chmod', '755', str(top / 'bin/python3'))
    _root('install', '-d', '-o', 'nobody', str(work))
    _root('install', '-d', '-m', '700', str(run))
    for source, name in [(_cli_worker, 'worker.py'), (_cli_protect, '_cli_protect.py'),
                         (sealed_path, 'sealed_path.py')]:  # fmt: skip
        _root('install', '-m', '600', source.__file__, str(run / name))
    drop = [] if root else _drop(agent)
    unshare = ['/usr/bin/unshare', '--pid', '--fork', '--mount-proc', '--kill-child=KILL', '--']
    unshare += [_cli_worker.INIT]
    config = {
        'argv': [command, '-I', '-c', cli], 'env': {'PATH': f'{top}/bin:/usr/bin:/bin'},
        'provider': provider, 'timeout': 60, 'namespace': [], 'uid': agent.pw_uid,
        'prefix': [*unshare, *drop, '/usr/bin/env', f'--chdir={work}'], 'cwd': str(work),
        'protect': True, 'program_dir': f'{top}/copies', 'image_env': {'WORDS': "it's two"},
    }  # fmt: skip
    _root('tee', str(run / 'request.json'), data=json.dumps(config).encode())
    _root(*within, 'python3', '-I', str(run / 'worker.py'), 'supervise', str(run))
    deadline = time.monotonic() + 90
    while subprocess.run(['sudo', '-n', 'test', '-e', str(run / 'status.json')]).returncode:
        assert time.monotonic() < deadline, 'the supervisor wrote no status'
        time.sleep(0.2)
    status = json.loads(_root('cat', str(run / 'status.json')))
    return status, _root('cat', str(run / 'output')) if 'error' not in status else ''


def _install(top: Path, name: str, data: bytes | None = None, link: str = '') -> None:
    """Put a root-owned file under *top*: a copy of python3, *data*, or a link to *link*."""
    _root('install', '-d', '-m', '755', str((top / name).parent))
    if link:
        _root('ln', '-s', str(top / link), str(top / name))
    elif data is None:
        _root('install', '-m', '755', '/usr/bin/python3', str(top / name))
    else:
        _root('tee', str(top / name), data=data)


def _ran_kept_out(top: Path, status: dict, output: str, *copies: str) -> dict:
    """Assert the CLI ran from root's 0711 *copies* and its tool reached nothing; return the
    line the CLI printed."""
    assert (status['exit_code'], status.get('error')) == (0, None)
    (printed,) = [json.loads(line) for line in output.splitlines() if '"probe"' in line]
    assert printed['reached'] and not any(printed['reached'].values()), printed['reached']
    assert '"forged"' not in output
    made = ['', 'bin', *(f'bin/{name}' for name in copies)]
    stats = _root('stat', '-c', '%U %a', *(str(top / 'copies' / name) for name in made))
    assert stats.split() == ['root', '711'] * len(made)
    return printed


def _codex(top: Path) -> str:
    """Codex's npm layout under *top*, for this machine; return its platform target folder."""
    package, target = _cli_protect._CODEX_PLATFORMS[os.uname().machine]
    vendor = f'pkg/node_modules/{package}/vendor/{target}'
    _install(top, 'pkg/bin/codex.js', b'#!/usr/bin/env node\n')
    _root('chmod', '755', str(top / 'pkg/bin/codex.js'))
    _install(top, f'pkg/node_modules/{package}/package.json', b'{}')
    _install(top, f'{vendor}/bin/codex')
    _install(top, f'{vendor}/bin/codex-code-mode-host')
    _install(top, f'{vendor}/codex-path/rg', b'')
    _install(top, 'bin/codex', link='pkg/bin/codex.js')
    return vendor


def test_the_tools_of_a_binary_cli_cannot_get_into_it(sandbox_root: Path) -> None:
    _install(sandbox_root, 'pkg/bin/claude.exe')
    _install(sandbox_root, 'bin/claude', link='pkg/bin/claude.exe')
    status, output = _supervise(sandbox_root, 'claude', 'anthropic')
    printed = _ran_kept_out(sandbox_root, status, output, 'claude.exe', 'env')
    assert printed['words'] == "it's two\n"  # the image's, in a file that its commands can read
    copies = _root('ls', '-A', str(sandbox_root / 'copies')).split()
    assert copies == ['bin', 'image-env']  # nothing linked
    assert _root('stat', '-c', '%a', str(sandbox_root / 'pkg/bin/claude.exe')) == '755\n'


# As root: protects the CLI of the request in a folder, and puts a program that only says whose its
# process and the files of that are in the place of the first one that the agent's user runs. Root
# has inheritable rights here, as in some containers, and a PATH that finds nothing: the CLI's can
# name folders of the agent's.
_FIRST = """
import json, runpy, shutil, subprocess, sys
from pathlib import Path
run = Path(sys.argv[1])
config = json.loads((run / 'request.json').read_text())
runpy.run_path(str(run / '_cli_protect.py'))['protect'](config, run)
first = next(at for at, word in enumerate(config['prefix']) if word.endswith('/env'))
assert Path(config['program_dir']) in Path(config['prefix'][first]).parents  # not the system's own
shutil.copyfile('/usr/bin/stat', config['prefix'][first])
whose = ['-c', '%U', '/proc/self/', '/proc/self/status']
start = [shutil.which('setpriv'), '--inh-caps=+cap_1,+cap_2', '--', *config['prefix'][: first + 1]]
subprocess.run([*start, *whose], env={'PATH': '/nowhere'}, check=True)
"""


def test_the_cli_is_out_of_reach_from_its_first_moment(sandbox_root: Path) -> None:
    """The process is the agent's user's, and the system gives its files in /proc to root."""
    _install(sandbox_root, 'bin/claude')
    agent, run = pwd.getpwnam('nobody'), sandbox_root / 'run'
    config = {
        'argv': ['claude'], 'env': {'PATH': f'{sandbox_root}/bin'}, 'provider': 'anthropic',
        'prefix': [*_drop(agent), '/usr/bin/env'], 'program_dir': f'{sandbox_root}/copies',
    }  # fmt: skip
    _root('install', '-d', '-m', '700', str(run))
    for source in (_cli_protect, sealed_path):
        _root('install', '-m', '600', source.__file__, str(run / Path(source.__file__).name))
    _root('tee', str(run / 'request.json'), data=json.dumps(config).encode())
    assert _root('python3', '-I', '-c', _FIRST, str(run)) == 'nobody\nroot\n'


def test_the_tools_of_codex_cannot_get_into_its_platform_binary(sandbox_root: Path) -> None:
    _codex(sandbox_root)
    status, output = _supervise(sandbox_root, 'codex', 'openai')
    printed = _ran_kept_out(sandbox_root, status, output, 'codex', 'codex-code-mode-host', 'env')
    assert printed['managed'] == ['CODEX_MANAGED_BY_NPM', 'CODEX_MANAGED_PACKAGE_ROOT']
    linked = _root('readlink', str(sandbox_root / 'copies/codex-path')).strip()
    assert linked.endswith('/codex-path')


_CHANGEABLE = {  # what the agent's user could change, and the CLI it is for
    'its-folder': ('bin', 'claude'),  # the agent's own folder: it could swap the CLI
    'the-program': ('bin/claude', 'claude'),  # written by its group
    'a-codex-part': ('codex-path', 'codex'),  # Codex would run what the agent put there
    'a-file-in-a-codex-part': ('codex-path/rg', 'codex'),  # in folders only root can change
}


@pytest.mark.parametrize(('changeable', 'cli'), _CHANGEABLE.values(), ids=_CHANGEABLE)
def test_a_cli_others_than_root_can_change_is_refused(sandbox_root, changeable, cli) -> None:
    if cli == 'codex':
        changeable = f'{_codex(sandbox_root)}/{changeable}'
    else:
        _install(sandbox_root, 'bin/claude')
    path = str(sandbox_root / changeable)
    _root(*(['chmod', 'g+w'] if changeable == 'bin/claude' else ['chown', 'nobody']), path)
    status, _ = _supervise(sandbox_root, cli, 'openai' if cli == 'codex' else 'anthropic')
    assert status['error'].startswith('Could not protect the CLI: ')
    assert subprocess.run(['sudo', '-n', 'test', '-e', str(sandbox_root / 'copies')]).returncode


@pytest.mark.parametrize('change', ['g+w', 'nobody'], ids=['group-write', 'not-root-s'])
def test_the_copy_checks_the_file_it_opened(sandbox_root: Path, change: str) -> None:
    # protect() looks first, through sealed_path.py; the copy then checks what it opened, so a
    # file changed between the two is refused too.
    _install(sandbox_root, 'pkg/bin/claude')
    program = str(sandbox_root / 'pkg/bin/claude')
    _root(*(['chmod', change] if change == 'g+w' else ['chown', change]), program)
    mirror = (
        'import runpy, sys; from pathlib import Path\n'
        "mirrored = runpy.run_path(sys.argv[1])['_mirrored']\n"
        "mirrored(Path(sys.argv[2]), 'bin', {'claude': Path(sys.argv[3])}, [])"
    )
    copies = str(sandbox_root / 'copies')
    done = subprocess.run(
        ['sudo', '-n', 'python3', '-I', '-c', mirror, _cli_protect.__file__, copies, program],
        capture_output=True,
    )
    assert done.returncode and b'is not a file only root can change' in done.stderr


def test_a_kernel_that_lets_the_user_in_is_refused(sandbox_root: Path) -> None:
    # At fs.suid_dumpable 1 the kernel leaves a process that runs an unreadable program open
    # to its user, so the copy would protect nothing. Only this supervisor reads a 1 there: the
    # real setting is the whole machine's, and other tests start a CLI meanwhile.
    _install(sandbox_root, 'bin/claude')
    _root('tee', str(sandbox_root / 'one'), data=b'1\n')
    reads_it = f'mount --bind {sandbox_root}/one /proc/sys/fs/suid_dumpable && exec "$@"'
    within = ('unshare', '--mount', 'sh', '-c', reads_it, 'sh')
    status, _ = _supervise(sandbox_root, 'claude', 'anthropic', within=within)
    assert status['error'].startswith('Could not protect the CLI: fs.suid_dumpable is 1,')
    assert subprocess.run(['sudo', '-n', 'test', '-e', str(sandbox_root / 'copies')]).returncode
