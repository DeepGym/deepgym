"""An answer stays in the one sandbox that it was given: it makes no namespaces of its own."""

from __future__ import annotations

import errno
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import DeepGym, solution_runtime
from deepgym.judge import RUNTIME_SOURCE, local_isolation_kind
from deepgym.models import Environment
from deepgym.solution_runtime import _CALLS, _SLOWS, _filter, _one_sandbox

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
    ('machine', 'kind', 'clone', 'unshare', 'read'),
    [
        ('x86_64', _X86_64, 56, 272, 0),
        ('x86_64', _X86_64, 56 | 1 << 30, 272 | 1 << 30, 0),
        ('x86_64', _X86, 120, 310, 3),
        ('aarch64', _ARM64, 220, 97, 63),
        ('aarch64', _ARM, 120, 337, 3),
    ],
    ids=['x86-64', 'x32', 'x86', 'arm64', 'arm'],
)
def test_the_program_refuses_a_user_namespace_and_nothing_else(
    machine: str, kind: int, clone: int, unshare: int, read: int
) -> None:
    program = _one_sandbox(machine)
    clone3 = 435 | clone & 1 << 30

    assert _says(program, kind, clone, _USER | 17) == _REFUSE
    assert _says(program, kind, unshare, _USER | 0x20000) == _REFUSE
    assert _says(program, kind, clone3, 0x7F0000001000, 88) == _UNKNOWN
    assert _says(program, kind, clone, _THREAD) == _ALLOW
    assert _says(program, kind, clone, 17) == _ALLOW  # A plain fork.
    assert _says(program, kind, unshare, 0x400) == _ALLOW  # Files of its own.
    assert _says(program, kind, read, _USER, _USER, _USER) == _ALLOW


def test_it_refuses_a_program_of_a_kind_that_this_machine_does_not_run() -> None:
    assert _says(_one_sandbox('x86_64'), _ARM64, 63) == _REFUSE
    assert _one_sandbox('s390x') == b''
    assert set(_CALLS) == {'x86_64', 'aarch64'}


_VIA = 'Mitigation: Speculative Store Bypass disabled via prctl'


@pytest.mark.parametrize(
    ('says', 'release', 'filters'),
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
def test_there_is_none_where_it_would_slow_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, says: str | None, release: str, filters: bool
) -> None:
    place = tmp_path / 'says'
    if says is not None:
        place.write_text(f'{says}\n')
    monkeypatch.setattr(solution_runtime, '_SLOWS', str(place))
    machine = SimpleNamespace(machine='x86_64', release=release)
    monkeypatch.setattr(solution_runtime.os, 'uname', lambda: machine)

    assert bool(_filter()) is filters


_TRIES = """
import ctypes, errno, multiprocessing, os, subprocess, sys, threading

libc = ctypes.CDLL(None, use_errno=True)
said = []
for flags in (0x10000000, 0x10000000 | 0x08000000, 0x08000000):  # user, both, IPC
    said.append(errno.errorcode[ctypes.get_errno()] if libc.unshare(flags) else 'made')
threading.Thread(target=said.append, args=['thread']).start()
said.append(subprocess.run(['echo', 'program'], capture_output=True, text=True).stdout.strip())
with multiprocessing.get_context('fork').Pool(2) as pool:
    said.append(sum(pool.map(abs, [-1, 2])))
with open('/proc/self/status') as status:
    said.append(dict(line.split(':', 1) for line in status)['Seccomp'].strip())
print(*said)


def f():
    return ' '.join(map(str, said))
"""


@needs_bwrap
@pytest.mark.parametrize('way', ['run_solution(path).stdout.strip()', 'load_solution(path).f()'])
@pytest.mark.parametrize('confined', [False, True], ids=['a run', 'a mutant'])
@pytest.mark.parametrize(
    ('says', 'ends'),
    [(_VIA, 'EPERM EPERM EPERM thread program 3 2'), (f'{_VIA} and seccomp', 'thread program 3 0')],
    ids=['with the filter', 'where it would slow it'],
)
def test_an_answer_makes_none_and_all_else_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, way: str, confined: bool, says: str, ends: str
) -> None:
    (place := tmp_path / 'says').write_text(says)
    source = RUNTIME_SOURCE.replace(_SLOWS, str(place))
    monkeypatch.setattr('deepgym.judge.RUNTIME_SOURCE', source)
    code = (
        'from deepgym_solution import load_solution, run_solution\n\n'
        f'def verify(path, test_cases_path=None):\n    said = {way}\n'
        "    return {'score': 1.0, 'details': said}\n"
    )
    env = Environment(task='t', verifier_code=code, case_timeout=30)
    result = DeepGym(mode='local', confine_local_judge=confined).run(env, _TRIES)
    assert result.output.endswith(ends), result
