"""An answer stays in the one sandbox that it was given, as in Docker."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import struct
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.judge import RUNTIME_SOURCE, local_isolation_kind
from deepgym.models import Environment
from deepgym.solution_runtime import _CALLS, _SLOWS, _filter, _one_sandbox, _own_process_1

needs_bwrap = pytest.mark.skipif(local_isolation_kind() != 'bwrap', reason='needs bwrap')

_ALLOW, _REFUSE, _UNKNOWN = 0x7FFF0000, 0x50000 | errno.EPERM, 0x50000 | errno.ENOSYS
_USER, _THREAD = (
    0x10000000,
    0x003D0F00,
)  # a user namespace, and what a C library starts a thread with
_X86_64, _X86, _ARM64, _ARM = 0xC000003E, 0x40000003, 0xC00000B7, 0x40000028


def _says(program: bytes, kind: int, call: int, *arguments: int) -> int:
    """What the kernel does with *call* by this *program*: a few lines of its own interpreter."""
    told = struct.pack('<iIQ6Q', call, kind, 0, *(*arguments, 0, 0, 0, 0, 0, 0)[:6])
    steps = [struct.unpack_from('<HBBI', program, at) for at in range(0, len(program), 8)]
    at = value = 0
    while True:
        code, if_so, if_not, given = steps[at]
        at += 1
        if code == 0x06:
            return given
        if code == 0x20:
            (value,) = struct.unpack_from('<I', told, given)
        elif code == 0x54:
            value &= given
        else:
            at += if_so if {0x15: value == given, 0x45: bool(value & given)}[code] else if_not


@pytest.mark.parametrize(
    ('machine', 'kind', 'bit', 'clone', 'unshare', 'keys', 'syslog'),
    [
        ('x86_64', _X86_64, 0, 56, 272, 248, 103),
        ('x86_64', _X86_64, 1 << 30, 56, 272, 248, 103),
        ('x86_64', _X86, 0, 120, 310, 286, 103),
        ('aarch64', _ARM64, 0, 220, 97, 217, 116),
        ('aarch64', _ARM, 0, 120, 337, 309, 103),
    ],
    ids=['x86-64', 'x32', 'x86', 'arm64', 'arm'],
)
def test_the_program_refuses_these_calls_and_no_other(
    machine: str, kind: int, bit: int, clone: int, unshare: int, keys: int, syslog: int
) -> None:
    program = _one_sandbox(machine)

    def calls(says: int, *arguments: int) -> set[int]:
        """Which calls it answers like this if they get these arguments."""
        return {n for n in range(600) if _says(program, kind, n | bit, *arguments) == says}

    always = {keys, keys + 1, keys + 2, syslog}
    assert calls(_REFUSE, _USER | 17, _USER, _USER) == {clone, unshare, *always}
    for other in (0, _THREAD, 17, 0x400):  # A thread, a plain fork, files of its own.
        assert calls(_REFUSE, other) == always
        assert calls(_UNKNOWN, other) == {435}  # clone3
    assert len(calls(_ALLOW)) == 600 - 5


def test_it_refuses_a_program_of_a_kind_that_this_machine_does_not_run() -> None:
    assert _says(_one_sandbox('x86_64'), _ARM64, 63) == _REFUSE
    assert _one_sandbox('s390x') == b''
    assert set(_CALLS) == {'x86_64', 'aarch64'}


_VIA = 'Mitigation: Speculative Store Bypass disabled via prctl'


@pytest.mark.parametrize(
    ('says', 'release', 'by_bwrap'),
    [
        (f'{_VIA} and seccomp', '5.15.0-91-generic', False),
        (f'{_VIA} and seccomp', '6.8.0', False),  # As somebody can set it by hand.
        (_VIA, '5.15.0-91-generic', True),  # As a distribution can carry it back.
        ('Not affected', '5.4.0', True),
        ('Vulnerable', '5.4.0', True),
        (None, '5.15.0-91-generic', False),
        (None, '4.18.0-553.el8_10.x86_64', False),
        (None, '5.16.0', True),
        (None, '6.1.190+', True),
        (None, '10.0', True),
    ],
)
def test_bubblewrap_sets_it_only_where_that_slows_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, says: str | None, release: str, by_bwrap: bool
) -> None:
    """Elsewhere the answer's first process does, and never both. Without a sandbox nobody does."""
    place = tmp_path / 'says'
    if says is not None:
        place.write_text(f'{says}\n')
    monkeypatch.setattr(solution_runtime, '_SLOWS', str(place))
    machine = SimpleNamespace(machine='x86_64', release=release)
    monkeypatch.setattr(solution_runtime.os, 'uname', lambda: machine)

    for kind, by_itself in (('bwrap', not by_bwrap), ('none', False)):
        monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps({'kind': kind}))
        assert (bool(_filter()), bool(_own_process_1())) == (by_bwrap, by_itself)
    machine.machine = 's390x'
    assert (_filter(), _own_process_1()) == (b'', '')


@pytest.mark.parametrize('closed', [0, 1, 2])
def test_bubblewrap_gets_it_with_a_standard_file_closed(tmp_path: Path, closed: int) -> None:
    """A pipe takes the first free number, and the new process has files of its own at these."""
    reads = 'import os, sys; os.write(1, os.read(int(sys.argv[2]), 99))'
    (bwrap := tmp_path / 'bwrap').write_text(f'#!{sys.executable}\n{reads}\n')
    bwrap.chmod(0o755)
    verifier = f"""
import os
from subprocess import PIPE
from deepgym import solution_runtime as runtime
runtime._filter = lambda: b'the filter'
os.close({closed})
options = {{'stdin': PIPE, 'stdout': PIPE, 'stderr': PIPE, 'env': {{'PATH': {str(tmp_path)!r}}}}}
runtime._fill_standard_files()
assert runtime._popen(['bwrap'], **options).communicate() == (b'the filter', b'')
"""
    given = os.environ | {'DEEPGYM_ISOLATION': json.dumps({'kind': 'bwrap'})}
    subprocess.run([sys.executable, '-c', verifier], env=given, check=True, timeout=60)


def test_our_own_way_sets_the_same_filter_and_slows_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (place := tmp_path / 'says').write_text(f'{_VIA} and seccomp\n')
    monkeypatch.setattr(solution_runtime, '_SLOWS', str(place))
    monkeypatch.setenv('DEEPGYM_ISOLATION', json.dumps({'kind': 'bwrap'}))
    calls, refused = [], set()

    def call(address: int, given: tuple[int, int, int, bytes]) -> int:
        steps, program = struct.unpack('HP', given[3])
        calls.append((*given[:3], ctypes.string_at(program, 8 * steps)))
        return -1 if given[2] in refused else 0

    kernel = SimpleNamespace(dlopen=lambda *_: 0, dlsym=lambda *_: 0, call_function=call)
    monkeypatch.setitem(sys.modules, '_ctypes', kernel)
    monkeypatch.setattr(os, 'fork', lambda: 0)
    for machine, number in (('x86_64', 317), ('aarch64', 277)):
        uname = SimpleNamespace(machine=machine, release='5.15.0')
        monkeypatch.setattr(solution_runtime.os, 'uname', lambda uname=uname: uname)
        # The 4 is the flag SECCOMP_FILTER_FLAG_SPEC_ALLOW, which gVisor refuses.
        for refused, flags in ((set(), [4]), ({4}, [4, 0]), ({4, 0}, [4, 0])):
            calls.clear()
            with pytest.raises(OSError, match='no filter') if 0 in refused else nullcontext():
                exec(_own_process_1())
            assert calls == [(number, 1, flag, _one_sandbox(machine)) for flag in flags]


def _kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, says: str, *lacks: tuple[str, str]
) -> None:
    """Have the judge find a kernel that *says* this of the CPU, and *lacks* something. A first
    process of our own gets no CPU there for a while after it has started the answer's."""
    (place := tmp_path / 'says').write_text(says)
    source = RUNTIME_SOURCE.replace(_SLOWS, str(place))
    late = ('if solution:\n', "if solution:\n    __import__('time').sleep(0.5)\n")
    for has, instead in (late, *lacks):
        assert source.count(has) == 1, has
        source = source.replace(has, instead)
    monkeypatch.setattr('deepgym.judge.RUNTIME_SOURCE', source)


_TRIES = """
import ctypes, errno, multiprocessing, os, subprocess, sys, threading

libc = ctypes.CDLL(None, use_errno=True)
said = []
add_key, request_key, keyctl, syslog = {calls}
own = -2  # The keyring of this process alone.
for call in (
    (add_key, b'user', b'one', b'text', 4, own),
    (request_key, b'user', b'one', None, own),
    (keyctl, 0, own, 1),
    (syslog, 10, None, 0),
    (unshare := {unshare}, 0x10000000),  # A user namespace.
    (unshare, 0x10000000 | 0x08000000),
    (unshare, 0x08000000),  # An IPC namespace.
):
    said.append(errno.errorcode[ctypes.get_errno()] if libc.syscall(*call) < 0 else 'done')
threading.Thread(target=said.append, args=['thread']).start()
said.append(subprocess.run(['echo', 'program'], capture_output=True, text=True).stdout.strip())
with multiprocessing.get_context('fork').Pool(2) as pool:
    said.append(sum(pool.map(abs, [-1, 2])))
filters = set()
for process in filter(str.isdigit, os.listdir('/proc')):  # All that are in there, its first too.
    with open(f'/proc/{{process}}/status') as status:
        filters.add(dict(line.split(':', 1) for line in status)['Seccomp'].strip())
print(*said, *sorted(filters))


def f():
    return ' '.join(map(str, [*said, *sorted(filters)]))
"""
_REFUSED = f'{"EPERM " * 7}thread program 3 2'
_NOT_REFUSED = 'thread program 3 0'
_CTYPES = ('import _ctypes, _signal', 'import _no_such_module')
_FLAG = (', 1, 4, given', ', 1, 1 << 10, given')  # Which no kernel knows.
_NETWORK = ('_makes_network = False', '_makes_network = True')


@needs_bwrap
@pytest.mark.parametrize('way', ['run_solution(path).stdout.strip()', 'load_solution(path).f()'])
@pytest.mark.parametrize(
    ('says', 'confined', 'lacks', 'ends'),
    [
        (_VIA, False, [], _REFUSED),
        (_VIA, False, [_NETWORK], _REFUSED),
        (_VIA, True, [], _REFUSED),
        (f'{_VIA} and seccomp', False, [], _REFUSED),
        (f'{_VIA} and seccomp', False, [_FLAG, _NETWORK], _REFUSED),
        (f'{_VIA} and seccomp', True, [], _NOT_REFUSED),
        (f'{_VIA} and seccomp', False, [_CTYPES], _NOT_REFUSED),
    ],
    ids=[
        *('bwrap', 'bwrap in our network', 'a mutant, bwrap'),
        *('our own way', 'in gVisor', 'a mutant, no way', 'no ctypes'),
    ],
)
def test_what_is_refused_is_an_ordinary_error_and_all_else_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    way: str,
    says: str,
    confined: bool,
    lacks: list[tuple[str, str]],
    ends: str,
) -> None:
    _kernel(tmp_path, monkeypatch, says, *lacks)
    code = (
        'from deepgym_solution import load_solution, run_solution\n\n'
        f'def verify(path, test_cases_path=None):\n    said = {way}\n'
        "    return {'score': 1.0, 'details': said}\n"
    )
    _, unshare, *calls = next(iter(_CALLS[os.uname().machine].values()))
    env = Environment(task='t', verifier_code=code, case_timeout=30)
    result = DeepGym(mode='local', confine_local_judge=confined).run(
        env, _TRIES.format(calls=calls, unshare=unshare)
    )
    assert result.output.endswith(ends), result


_ENDS = """
import os, signal, subprocess, sys, time

signal.signal(signal.SIGINT, lambda *_: print('interrupted'))
os.killpg(0, signal.SIGINT)  # The first process in there is in this group too.
said, says = os.pipe()
if os.fork() == 0:
    orphan = os.fork()
    if orphan:
        os.write(says, str(orphan).encode())
    os._exit(0)
os.wait()
orphan = os.read(said, 9).decode()
while os.path.exists(f'/proc/{orphan}'):  # Until somebody has taken note of its end.
    time.sleep(0.01)
held = [os.readlink(f'/proc/1/fd/{file}') for file in os.listdir('/proc/1/fd')]
print(os.getpid(), os.getppid(), os.getsid(0), any('pipe' in file for file in held), flush=True)
subprocess.Popen(['sleep', '60'])
"""


@needs_bwrap
@pytest.mark.parametrize(
    ('end', 'code'), [('sys.exit(3)', 3), ('os.kill(os.getpid(), signal.SIGKILL)', 137)]
)
@pytest.mark.parametrize('says', [_VIA, f'{_VIA} and seccomp'], ids=['bwrap', 'our own way'])
def test_a_script_finds_the_same_and_ends_the_same_in_both_ways(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, says: str, end: str, code: int
) -> None:
    _kernel(tmp_path, monkeypatch, says)
    verifier = (
        'import time\nfrom deepgym_solution import run_solution\n\n'
        'def verify(path, test_cases_path=None):\n'
        '    began, run = time.monotonic(), run_solution(path, timeout=20)\n'
        '    said = run.returncode, run.stdout, run.stderr, time.monotonic() - began < 10\n'
        "    return {'score': 1.0, 'details': repr(said)}\n"
    )
    result = DeepGym(mode='local').run(Environment(task='t', verifier_code=verifier), _ENDS + end)
    ends = repr((code, 'interrupted\n2 1 1 False\n', '', True))
    assert result.output.endswith(ends), result
