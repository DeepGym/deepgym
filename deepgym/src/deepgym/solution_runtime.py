"""Run untrusted solution code in its own isolated process, away from the judge.

Verifiers (the judge) use this instead of importing or running the solution
themselves::

    from deepgym_solution import load_solution, run_solution

    solution = load_solution(solution_path)    # module proxy; every call runs remotely
    result = solution.to_cents('1,234.50')      # per-call timeout, plain data only

    proc = run_solution(solution_path, cwd=work_dir, env={'OUT': work_dir})  # as a script

    # As a client of a server the judge runs on 127.0.0.1:port; no other network.
    proc = run_solution(solution_path, [f'http://127.0.0.1:{port}/'], loopback_port=port)

    # A repo task: apply the model's diff to fixture files in memory, then import the result.
    files = apply_patch(solution_source(solution_path), {'calc.py': fixture_text})
    solution = load_files(files, 'calc.py')

The solution process can't read the judge's files or memory, so it can't see
expected answers, patch the verifier, or print a fake score. Only plain data
crosses the boundary (None, bool, int, float, complex, str, bytes, list, tuple,
set, frozenset, dict, and the values of Python's own in :data:`_VALUES`, such as a
Decimal or a date). Any other object comes back as an opaque handle, so a value that
claims to equal everything can't fake a pass.

Each call is bounded by DEEPGYM_CASE_TIMEOUT (or the limit a ``with case_timeout(s):``
block sets) and by the run's overall DEEPGYM_DEADLINE, so a slow case fails on its own
instead of sinking the run. Neither counts what the solution waited for a CPU that other
programs used, and the run leaves out its starts too (see :class:`_Clock`), for up to
DEEPGYM_STRETCH seconds past the deadline.

Every outcome of a solution call gets exactly one classification:

* Solution fault, a judged 0: the solution raises, exits (any code, or early), is
  signalled or killed, times out, runs out of memory, returns invalid or unparseable
  output, breaks the protocol or closes its pipe, or exhausts a resource (disk, inodes,
  processes, file descriptors), even when that makes the verifier's own later reads or
  writes fail. Each reaches the verifier as a :class:`SolutionError`; uncaught, the
  crash guard scores it 0 (``error_type`` solution_timeout for a timeout).
* Infra, no verdict: the preflight before any solution code runs fails (too little free
  disk or inodes, an isolation launcher that can't start code), or the runtime can't
  launch or hand-shake before then. That raises :class:`LaunchError`, which a verifier
  lets propagate (it isn't an ``Exception``); the crash guard then ends the run with no
  verdict. A full disk is :class:`SandboxFullError`, which a session charges to an agent
  that has acted. A kernel that has no namespace left for the launcher is
  :class:`NoNamespaceError`, also after solution code has run, and only once the run can
  wait no longer (see :func:`_until_it_starts`). Provider and transport failures, and the
  verifier's own setup failing before it starts the solution, are no verdict outside this
  file.
* Anything else, once solution code has run (see :func:`consulted`): solution fault. But if only
  other processes of the verifier have had the solution, as in a pool, a later start that fails
  there and a time limit are no verdict, nor is what fails there after one of these (see
  :attr:`SolutionError._excused`), nor what the verifier then says itself (see
  :func:`made_after_a_cut`).

So a solution can't dodge its score by breaking the verifier. Load test data before
the solution: a verifier that fails after starting it scores 0.

Stdlib only: this file is copied next to the verifier as ``deepgym_solution.py``
and also runs as the solution-side server (``python -I deepgym_solution.py --serve``),
loopback forwarder (``--forward``), judge confiner (``--confine``) and solution watcher
(``--watch``), which kills what a judge started if the judge dies first.
"""

from __future__ import annotations

import _thread  # An alarm that goes off in threading.Thread.start can raise a KeyError there.
import atexit
import base64
import builtins
import collections
import contextlib
import contextvars
import errno
import functools
import gc
import importlib.util
import itertools
import json
import math
import operator
import os
import re
import select
import selectors
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from stat import S_ISFIFO, S_ISREG
from types import CodeType, FrameType
from typing import IO, Any, NamedTuple, TypeVar

_PATH = '/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin'
# Huge ints (e.g. EvalPlus inputs) must survive json round trips on both sides.
if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)
_MAX_DEPTH = 100
# The most the judge holds in memory of one protocol message, a script's stdout or stderr,
# or an output file: more is the solution's failure, never cut to a prefix and graded.
_MAX_MESSAGE = 64 * 1024 * 1024
_LOAD_TIMEOUT_S = 30.0
_READY = '{"ready": true}\n'
"""The server's first line, written before it touches the solution."""
_CONFINE_GRACE_S = 3
"""Seconds past the deadline a confined judge gets; the host waits 5 (DEADLINE_GRACE_S)."""


_cache = functools.lru_cache(maxsize=None)  # functools.cache, which Python has since 3.9


class SolutionError(Exception):
    """Raise when the solution failed: it raised, exited, hung, died or broke the protocol.

    Every failure that comes from the solution process is one, so a verifier can tell it
    from its own failures and the sandbox's. A builtin exception the solution raised nearly
    always keeps its type too (``except ValueError`` still works), as does a timeout
    (``TimeoutError``, or ``subprocess.TimeoutExpired`` from :func:`run_solution`). An error of
    another class has the builtin types that this class inherits from.
    """

    _excused = False
    """Whether it may be no fault of the solution's in a process that the verifier started: the
    machine did not start the solution again, or was too busy for it to keep a time limit. Or that
    had happened there before (see :data:`_cut_off`)."""
    _made = 0, 0.0
    """The number of the process that made it, and when. Not known of one of a builtin type."""

    def __new__(cls, *args: object, **_: object) -> SolutionError:
        # Not __init__: a verifier's own kind of this error need not call that.
        error = super().__new__(cls, *args)
        vars(error).update(_excused=cls._excused or _cut_off, _made=(os.getpid(), time.time()))
        return error


class SolutionTimeoutError(SolutionError):
    """Raise when the solution runs past its time limit: a judged 0, never a verifier error.

    Also a ``TimeoutError``, or ``subprocess.TimeoutExpired`` from :func:`run_solution`.
    """

    _excused = True


_cut_off = False
"""Whether anything but the solution has ended a call or a start of it in this process, as a time
limit does, or an alarm of the verifier. All that it held is lost then, so what fails here later may
be no fault of its own."""


def _unless_cut_off(call: Callable[[], _Told]) -> _Told:
    """What *call* gives, which has the solution do something. Remember it if that is cut off."""
    global _cut_off
    try:
        return call()
    except BaseException as exc:
        if not isinstance(exc, SolutionError) or exc._excused:
            _cut_off = True
            _note_report('cut-off')
        raise


@_cache
def _marked(kind: type[Exception], base: type[SolutionError] = SolutionError) -> type[Exception]:
    """Return *kind* as a *base* too (see :class:`SolutionError`)."""
    itself = {'__module__': kind.__module__, '__reduce__': _handed_over}
    return type(kind.__name__, (kind, base), itself)


def _handed_over(error: SolutionError) -> tuple:
    """What :mod:`pickle` writes of an error of a :func:`_marked` type, which it can't find by its
    name. So a verifier can start the solution in processes of its own, as in a pool of them.

    One that is excused stays there: a verifier that catches it from a pool would count it."""
    kind = type(error).__bases__[0]
    itself, args, *state = kind.__reduce__(error)
    return (itself, args, *state) if error._excused else (_taken_over, (kind, args), *state)


def _taken_over(kind: type[Exception], args: tuple) -> Exception:
    return _marked(kind)(*args)


@_cache
def _also(kinds: tuple[type[Exception], ...]) -> type[SolutionError]:
    """:class:`SolutionError` as one of each of *kinds* too, which prints as it always does."""

    def handed_over(error: SolutionError) -> tuple:
        """What :mod:`pickle` writes of it. One that is excused leaves its process without the
        *kinds*: a verifier that asks a pool for one of them would count it."""
        return _of_kinds, (() if error._excused else kinds, *error.args), vars(error)

    # The __str__ of a KeyError puts the text in quotes.
    itself = {'__str__': Exception.__str__, '__reduce__': handed_over}
    return type('SolutionError', (SolutionError, *kinds), itself)


def _of_kinds(kinds: tuple[type[Exception], ...], *said: object) -> SolutionError:
    """A :class:`SolutionError` that says what it *said* and is one of each of *kinds* too, but for
    the first of them as long as these take more than a text."""
    if not kinds:
        return SolutionError(*said)
    return _ask(lambda: _also(kinds)(*said)) or _of_kinds(kinds[1:], *said)


class LaunchError(BaseException):
    """Raise when the judge can't start the solution's process (out of processes, say)
    before any solution code has run.

    The machine failed, not the solution: a verifier lets this propagate, so the run ends
    as a verifier error with no verdict instead of scoring the solution 0. It isn't an
    ``Exception``, so a verifier's ``except Exception`` can't turn it into a score. Once
    solution code has run, the same failure is a :class:`SolutionError` (see the module
    docstring).
    """


class SandboxFullError(LaunchError):
    """Raise when the disk where runs write has too little free space or inodes left, before
    any solution code has run.

    In a fresh sandbox that is the machine's failure, as any :class:`LaunchError` is. A
    session's agent shares the disk, so once it has acted it may have filled it: the
    session then scores it 0 (see ``deepgym.session.Session.score``).
    """


class NoNamespaceError(LaunchError):
    """Raise when the kernel has no namespace left for the solution's sandbox, whatever has run
    before: it frees them late, so a machine that starts many solutions runs out of them."""


# ---------------------------------------------------------------------------
# Plain-data encoding shared by both sides
# ---------------------------------------------------------------------------


_PLAIN = (bool, int, float, str, bytes, list, tuple, set, frozenset, dict)
_VALUES = {
    'Decimal': ('decimal', 'value'),
    'Fraction': ('fractions', 'numerator denominator'),
    'UUID': ('uuid', 'int'),
    'ZoneInfo': ('zoneinfo', 'key'),
    'date': ('datetime', 'year month day'),
    'datetime': ('datetime', 'year month day hour minute second microsecond tzinfo fold'),
    'time': ('datetime', 'hour minute second microsecond tzinfo fold'),
    'timedelta': ('datetime', 'days seconds microseconds'),
    'timezone': ('datetime', 'offset name'),
}
"""Classes of Python's own whose objects cross too: the module of each, and the arguments that make
one. The module is imported only when one comes, since most solutions never use it."""
_MAX_DIGITS = 1 << 17
"""With so many digits, written without an exponent, a Decimal or Fraction still crosses. ``int()``
or ``round()`` of it takes the judge up to half a second. ``int(Decimal('1E+999999'))`` takes it 20
seconds or more, and with a larger exponent it runs out of memory."""


def _plain(obj: Any) -> Any:
    """Turn builtin subclasses (Counter, IntEnum, np.float64...) and numpy scalars into
    their plain base type, so overridden methods like __eq__ never reach the judge. A subclass
    of complex stays what it is, and so a handle whose methods the judge can call."""
    if type(obj) in _PLAIN or obj is None:
        return obj
    if issubclass(type(obj), str):  # What it holds: for an enum, str() gives the member's name.
        return str.__str__(obj)
    for base in _PLAIN:
        if isinstance(obj, base):
            return base(obj)
    # A class that type() makes in an exec has no module.
    if getattr(type(obj), '__module__', None) == 'numpy' and getattr(obj, 'ndim', None) == 0:
        return obj.item()
    return obj


def _is_giant(kind: str, parts: Iterable[Any]) -> bool:
    """Whether these parts make a number of more than :data:`_MAX_DIGITS` digits."""

    def digits(part: Any) -> float:
        if kind == 'Fraction':  # Of two ints only: a short text can make a giant.
            return operator.index(part).bit_length() * math.log10(2)
        number, _, exponent = str.upper(part).partition('E')
        return len(number) + abs(float(exponent or 0))

    return kind in ('Decimal', 'Fraction') and any(digits(part) > _MAX_DIGITS for part in parts)


def _parts(obj: Any) -> list[Any] | None:
    """The arguments that make *obj* again, or None if it is not exactly one of :data:`_VALUES`, or
    a giant number. An object of a subclass may have methods for the judge to call, and so may one
    of a ``fractions.py`` that the solution brings."""
    kind = type(obj).__name__
    name, arguments = _VALUES.get(kind, ('', ''))
    module = sys.modules.get(name)
    if getattr(module, kind, None) is not type(obj):
        return None
    if not (getattr(module, '__file__', None) or '').startswith(os.path.dirname(os.__file__)):
        return None
    if kind == 'Decimal':
        parts = [str(obj)]
    elif kind == 'timezone':
        parts = [*obj.__getinitargs__()]  # its name only if it was given one
    else:
        parts = [getattr(obj, argument) for argument in arguments.split()]
    return None if _is_giant(kind, parts) else parts


def _made(data: dict, resolve: Callable[[dict], Any]) -> Any:
    """One of :data:`_VALUES` from its parts. If this Python can't make it, as it doesn't know the
    zone, it stays an object of the solution's."""
    try:
        kind, *parts = data['$v']
        name, arguments = _VALUES[kind]
        parts = [_decode(part, resolve) for part in parts]
        if _is_giant(kind, parts):
            raise ValueError(f'a {kind} with too many digits')
        make = getattr(importlib.import_module(name), kind)
        return make(**dict(zip(arguments.split(), parts)))
    except Exception as exc:
        if '$h' not in data or _by_a_handler(exc):
            raise
        return resolve(data)


def _encode(obj: Any, handles: dict[int, Any] | None, depth: int = 0) -> Any:
    """Encode *obj* as JSON-safe tagged data; unknown objects become handles or errors."""
    if depth > _MAX_DEPTH:
        raise ValueError('value is nested too deeply to send across the solution boundary')
    obj = _plain(obj)
    kind = type(obj)
    if obj is None or kind in (bool, int, str):
        return obj
    if kind is float:
        return obj if math.isfinite(obj) else {'$f': repr(obj)}
    if kind is complex:
        return {'$c': [_encode(part, handles) for part in (obj.real, obj.imag)]}
    if kind is list:
        return [_encode(item, handles, depth + 1) for item in obj]
    if kind in (tuple, set, frozenset):
        tag = {tuple: '$t', set: '$s', frozenset: '$fs'}[kind]
        return {tag: [_encode(item, handles, depth + 1) for item in obj]}
    if kind is dict:
        return {
            '$d': [
                [_encode(k, handles, depth + 1), _encode(v, handles, depth + 1)]
                for k, v in obj.items()
            ]
        }
    if kind is bytes:
        return {'$b': base64.b64encode(obj).decode('ascii')}
    if isinstance(obj, _RemoteObject):
        return {'$h': obj._handle}
    value: dict[str, Any] = {}
    if (parts := _parts(obj)) is not None:
        parts = [_encode(part, handles) for part in parts]
        value = {'$v': [kind.__name__, *parts]}
        # The judge may not know a zone, so that and what is in it go as an object too.
        in_a_zone = any(type(part) is dict and '$h' in part for part in parts)
        if handles is None or not (in_a_zone or kind.__name__ == 'ZoneInfo'):
            return value
    if handles is None:
        raise TypeError(f'cannot send {kind.__name__} to the solution; use plain data')
    handle = next(reversed(handles)) + 1  # after the last one
    handles[handle] = obj
    return {**value, '$h': handle, 'type': kind.__name__}


def _decode(data: Any, resolve: Callable[[dict], Any]) -> Any:
    """Rebuild plain Python data from the tagged encoding; *resolve* maps handle tags."""
    if isinstance(data, list):
        return [_decode(item, resolve) for item in data]
    if not isinstance(data, dict):
        return data
    if '$f' in data:
        return float(data['$f'])
    if '$c' in data:
        real, imag = data['$c']
        return complex(_decode(real, resolve), _decode(imag, resolve))
    if '$t' in data:
        return tuple(_decode(item, resolve) for item in data['$t'])
    if '$s' in data:
        return {_decode(item, resolve) for item in data['$s']}
    if '$fs' in data:
        return frozenset(_decode(item, resolve) for item in data['$fs'])
    if '$d' in data:
        return {_decode(k, resolve): _decode(v, resolve) for k, v in data['$d']}
    if '$b' in data:
        return base64.b64decode(data['$b'])
    if '$v' in data:
        return _made(data, resolve)
    if '$h' in data:
        return resolve(data)
    raise ValueError(f'unknown value tag: {sorted(data)}')


# ---------------------------------------------------------------------------
# Launching code in the isolated domain
# ---------------------------------------------------------------------------


def _told() -> dict[str, str]:
    """What this judge was told as it began: how to start a solution, within which limits, and where
    the programs for that are. The verifier may clear or change its own environment, and its
    solutions run as before. It may do so before it loads this file, so what its crash guard has
    noted comes first (see deepgym.verifier_template). The environment counts in a program without
    one. Each process that the verifier starts is told the same, by the guard's note beside this
    file."""
    told = {
        name: value
        for name, value in os.environ.items()
        if name == 'PATH' or name.startswith('DEEPGYM_')
    }
    told.update(getattr(sys.modules['__main__'], '_dg_told', {}))
    if 'DEEPGYM_ISOLATION' not in told:
        folder = os.path.dirname(os.path.abspath(__file__))
        with contextlib.suppress(OSError), open(f'{folder}/.told', encoding='utf-8') as note:
            told.update(json.load(note))  # An error if empty, since the disk was full then.
    return told


_TOLD = _told()
"""Two of these the verifier may set for itself: the limit of a call (:func:`_call_timeout`) and the
Python for its solutions (:func:`_python`)."""


def _isolation() -> dict:
    return json.loads(_TOLD.get('DEEPGYM_ISOLATION', '{"kind": "none"}'))


def _python() -> str:
    """What runs the solutions. A verifier may put a Python of its own into DEEPGYM_PYTHON."""
    return os.environ.get('DEEPGYM_PYTHON') or _TOLD.get('DEEPGYM_PYTHON', sys.executable)


def _runtime() -> str:
    """Path of this file as the isolated solution can read it."""
    return _TOLD.get('DEEPGYM_RUNTIME', os.path.abspath(__file__))


_LOADS_COMPILED = """\
import sys
from importlib.machinery import SourceFileLoader
del sys.argv[0]
__file__, __name__ = sys.argv[0], 'deepgym_solution'
__loader__ = SourceFileLoader(__name__, __file__)
exec(__loader__.get_code(__name__))
__name__ = '__main__'
"""
"""Python compiles a script each time that it runs. This loads the script that is named after it as
an import does: from ``__pycache__`` if this Python compiled that from this source, else from the
source."""


_CALLED_FOR = {
    '--serve': '_serve(*sys.argv[2:])',
    '--forward': 'sys.exit(_forward(int(sys.argv[2]), sys.argv[3], sys.argv[4:]))',
    '--watch': '_watch()',
}
"""What this file does if it is started with each of these. The lines at its end do the same."""


def _runtime_argv(what: str, *args: str) -> list[str]:
    """What a Python needs to run this file for *what*, one of :data:`_CALLED_FOR`, with *args*.

    The compiled one is loaded only if the host says that it has put it there, where no solution can
    write. Either way one frame lies below the call, so a solution can recurse as deep.
    """
    if 'DEEPGYM_COMPILED' in _TOLD:
        code = _LOADS_COMPILED + _CALLED_FOR[what]
        return ['-I', '-B', '-c', code, _runtime(), what, *args]
    return ['-I', '-B', _runtime(), what, *args]


def _macos_profile(
    spec: dict, writable: Sequence[str], allow_fork: bool, loopback_port: int | None
) -> str:
    def paths(items: Sequence[str]) -> str:
        # In a string the profile's language takes every letter as it is, but for these two.
        names = [os.path.realpath(path).replace('\\', r'\\').replace('"', r'\"') for path in items]
        return ' '.join(f'(subpath "{name}")' for name in names) or '(literal "/nonexistent")'

    loopback = (
        f'(allow network-outbound (remote ip "localhost:{int(loopback_port)}"))'
        if loopback_port is not None
        else ''
    )

    # Later rules win: nothing is readable, then what the spec reads and the run's own
    # directories are (and the root directory itself, which dyld lists to start any
    # process), then the spec's hidden paths aren't. Denying data, not metadata, so tools
    # that resolve their working path (git) still work. No Mach IPC or AppleEvents: they
    # let a process ask launchd or another app to start something outside the sandbox. No
    # signals beyond the sandbox: the judge and every other process of this user are
    # outside it.
    return (
        f'(version 1)(allow default)(deny network*){loopback}(deny mach-lookup)'
        '(deny appleevent-send)(deny signal)(allow signal (target same-sandbox))'
        '(deny file-read-data (subpath "/"))'
        f'(allow file-read-data (literal "/") {paths([*spec["read"], *writable])})'
        f'(deny file-read-data {paths(spec["hide"])})'
        f'(deny file-write*)(allow file-write* {paths(writable)} (literal "/dev/null"))'
        # What it has open already, such as /dev/stdout.
        '(allow file-write-data (subpath "/dev/fd"))'
        # Without a separate user nothing contains a child that calls setsid(), so the
        # solution never forks (see run_solution); only a confined judge may.
        + ('' if allow_fork else '(deny process-fork)')
    )


@_cache
def _import_blocker() -> str:
    """A module that refuses to import, bound over each hidden package's ``__init__.py``."""
    path = os.path.join(os.path.dirname(_runtime()), '_hidden_package.py')
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write("raise ImportError('this package is hidden from the solution')\n")
    return path


def _share_with_solution(workdir: str) -> None:
    """Let the solution user write in *workdir* and read what the judge put there.

    Works through file descriptors opened with O_NOFOLLOW, so a symlink swapped
    in mid-walk is refused instead of followed to a judge-owned file.
    """
    no_follow = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    top = os.open(workdir, no_follow | os.O_DIRECTORY)
    try:
        os.fchmod(top, 0o777)
    finally:
        os.close(top)
    for _, dirs, files, dir_fd in os.fwalk(workdir, follow_symlinks=False):
        for name, flags, mode in [
            *((d, no_follow | os.O_DIRECTORY, 0o777) for d in dirs),
            *((f, no_follow, None) for f in files),
        ]:
            fd = _ask(functools.partial(os.open, name, flags, dir_fd=dir_fd))
            if fd is None:
                continue
            try:
                os.fchmod(fd, mode if mode is not None else os.fstat(fd).st_mode | 0o644)
            finally:
                os.close(fd)


def _open_by_path(stream: IO[bytes]) -> None:
    """Let a solution that runs as a user of its own open *stream* by path too, such as /dev/stdin.
    It is the judge's, and the solution has it open already."""
    if _isolation()['kind'] == 'user':
        _ask(lambda: os.fchmod(stream.fileno(), 0o666))  # Not every kernel has a mode for a pipe.


def _output_file() -> IO[bytes]:
    """A file for what a script prints. All goes to its end, so what the script writes to
    /dev/stdout by path does not get overwritten."""
    with _first_lock:
        import fcntl  # Unix only, like the sandboxes

        file = tempfile.TemporaryFile()
    fcntl.fcntl(file, fcntl.F_SETFL, os.O_APPEND)
    _open_by_path(file)
    return file


def _launch_argv(
    command: Sequence[str],
    workdir: str,
    extra_env: dict[str, str] | None = None,
    allow_fork: bool = False,
    loopback_port: int | None = None,
    as_process_1: bool = False,
) -> list[str]:
    """Wrap *command* to run as the isolated solution: empty env, writes only in *workdir*,
    reads only what the spec allows (see :func:`deepgym.judge.local_isolation`).

    *loopback_port* only matters on macOS, where the solution shares the judge's
    network stack; elsewhere :func:`_loopback` forwards the port. A ``none`` spec with
    ``no_fork`` (inside a macOS-confined judge, see :func:`_confine`) lets the command
    start no processes at all, *allow_fork* or not, as a macOS solution never may (see
    :func:`run_solution`). *as_process_1* says that the command begins with :data:`_PROCESS_1`.
    """
    spec = _isolation()
    writable = [workdir]
    clean = ['env', '-i', f'PATH={_PATH}', f'HOME={workdir}', f'TMPDIR={workdir}']
    clean += ['PYTHONDONTWRITEBYTECODE=1', *(f'{k}={v}' for k, v in (extra_env or {}).items())]
    kind = spec['kind']
    if kind == 'user':
        _share_with_solution(workdir)
        return [*spec['prefix'], *clean, *command]
    if kind == 'macos':
        profile = _macos_profile(spec, writable, allow_fork, loopback_port)
        return ['sandbox-exec', '-p', profile, *clean, *command]
    if kind == 'bwrap':
        # A fresh root holding only what the spec reads; the rest of the host isn't there. Its /dev
        # comes first, as it would cover what is in /dev/shm, where TMPDIR may lead.
        argv = ['bwrap', '--dev', '/dev', '--proc', '/proc']
        for path in spec['read']:
            link = os.path.islink(path)
            argv += ['--symlink', os.readlink(path), path] if link else ['--ro-bind', path, path]
        for path in spec['hide']:
            argv += ['--tmpfs', path]
            # An empty directory would still import, as a namespace package.
            if os.path.isfile(init := os.path.join(path, '__init__.py')):
                argv += ['--ro-bind', _import_blocker(), init]
        for path in writable:
            argv += ['--bind', path, path]
        # Started as root, as in many a container, bwrap leaves its capabilities to what it runs.
        argv += ['--cap-drop', 'ALL', '--remount-ro', '/', '--unshare-all']
        argv += ['--die-with-parent', '--new-session']
        if as_process_1:
            argv.append('--as-pid-1')
        argv += ['--chdir', workdir]
        if _makes_network:
            argv = [sys.executable, '-I', '-S', '-c', _OWN_NETWORK, *argv, '--share-net']
        return [*argv, *clean, *command]
    if spec.get('no_fork'):
        return [*clean, _python(), '-I', '-S', '-c', _NO_FORK, *command]
    return [*clean, *command]


LOOPBACK_UP = """
import fcntl, os, socket, struct, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
flags = struct.unpack('16sH', fcntl.ioctl(s, 0x8913, struct.pack('16sH', b'lo', 0)))[1]
fcntl.ioctl(s, 0x8914, struct.pack('16sH', b'lo', flags | 1))
"""
"""Bring up ``lo`` in a fresh network namespace, where it is down. Slim images have no ``ip``."""
_OWN_NETWORK = (
    """
import _ctypes, os
user, group = os.geteuid(), os.getegid()
unshare = _ctypes.dlsym(_ctypes.dlopen(None, 0), 'unshare')
if _ctypes.call_function(unshare, (0x50000000,)):
    raise OSError('no network for the sandbox')
for name, said in (
    ('setgroups', 'deny'), ('uid_map', f'{user} {user} 1'), ('gid_map', f'{group} {group} 1')
):
    with open(f'/proc/self/{name}', 'w') as file:
        file.write(said)
"""
    + LOOPBACK_UP
    + 'os.execvp(sys.argv[1], sys.argv[1:])\n'
)
"""Run as a prefix of bubblewrap: make the network of its sandbox, which has ``lo`` alone. That
takes a user namespace too (0x50000000 is CLONE_NEWUSER and CLONE_NEWNET). It is around the sandbox,
so nothing in there has a right over that network."""
_makes_network = False
"""Whether this judge makes the network of its sandboxes itself, since bubblewrap could not (see
:data:`_NOT_ALONE`)."""


_NEW_USER_NAMESPACE = 0x10000000
"""The flag that asks ``clone`` or ``unshare`` for one."""
_CLONE3 = 435
_CALLS = {
    'x86_64': {
        0xC000003E: (56, 272, 248, 249, 250, 103),
        0x40000003: (120, 310, 286, 287, 288, 103),
    },
    'aarch64': {
        0xC00000B7: (220, 97, 217, 218, 219, 116),
        0x40000028: (120, 337, 309, 310, 311, 103),
    },
}
"""For the machines that we know, the numbers of ``clone``, ``unshare``, ``add_key``,
``request_key``, ``keyctl`` and ``syslog``, by what the kernel calls the kind of a program: one of
64 bits and one of 32."""


def _one_sandbox(machine: str) -> bytes:
    """A seccomp program that refuses a user namespace, and so any other kind, which needs one
    first. It also refuses the kernel's keyring and its log. Nothing for a *machine* that we don't
    know.

    The kernel gives a program the number of a call, its kind and its arguments, in that order. Of
    ``clone3`` it shows no flags. So that one is said not to exist, and a C library takes ``clone``.
    """
    load, keep, equal, has, end = 0x20, 0x54, 0x15, 0x45, 0x06  # what each instruction does
    allow, refuse, unknown = 0x7FFF0000, 0x50000 | errno.EPERM, 0x50000 | errno.ENOSYS
    steps: list[tuple[int, int, int, int]] = []
    for kind, (clone, unshare, *for_all) in _CALLS.get(machine, {}).items():
        more = len(for_all)
        steps += [
            (load, 0, 0, 4),
            (equal, 0, 10 + more, kind),  # else on to the next kind, behind all of these
            (load, 0, 0, 0),
            (keep, 0, 0, 0xBFFFFFFF),  # x86-64 has each call twice, once with the bit left out here
            (equal, 6 + more, 0, _CLONE3),
            *((equal, 4 + more - at, 0, call) for at, call in enumerate(for_all)),
            (equal, 1, 0, clone),
            (equal, 0, 2, unshare),
            (load, 0, 0, 16),
            (has, 1, 0, _NEW_USER_NAMESPACE),
            (end, 0, 0, allow),
            (end, 0, 0, refuse),
            (end, 0, 0, unknown),
        ]
    if steps:
        steps.append((end, 0, 0, refuse))
    return b''.join(struct.pack('=HBBI', *step) for step in steps)


_SLOWS = '/sys/devices/system/cpu/vulnerabilities/spec_store_bypass'
"""What the kernel says of a protection of the CPU. It names seccomp where each program with a
filter has it for good, as on most x86-64 before Linux 5.16. Python then takes up to 1.6 times as
long."""


def _filter() -> bytes:
    """What :func:`_one_sandbox` gives for this machine if bubblewrap can set it: it slows no
    solution."""
    said = _ask(lambda: _read(_SLOWS))
    if said is None:
        slows = [int(number) for number in re.findall(r'\d+', os.uname().release)[:2]] < [5, 16]
    else:
        slows = 'seccomp' in said
    return b'' if slows else _one_sandbox(os.uname().machine)


_SECCOMP = {'x86_64': 317, 'aarch64': 277}
"""The number of ``seccomp``."""
_PROCESS_1 = """
import _ctypes, _signal, array, os, struct
program = array.array('B', bytes.fromhex('{program}'))
given = struct.pack('HP', len(program) // 8, program.buffer_info()[0])
call, syscall = _ctypes.call_function, _ctypes.dlsym(_ctypes.dlopen(None, 0), 'syscall')
if call(syscall, ({number}, 1, 4, given)) and call(syscall, ({number}, 1, 0, given)):
    raise OSError('no filter')
wait, closed = os.pipe()
solution = os.fork()
if solution:
    _signal.signal(_signal.SIGINT, _signal.SIG_DFL)
    os.closerange(3, max(map(int, os.listdir('/proc/self/fd'))) + 1)
    while (ended := os.wait())[0] != solution:
        pass
    how = ended[1]
    os._exit(os.WEXITSTATUS(how) if os.WIFEXITED(how) else 128 + os.WTERMSIG(how))
os.close(closed)
os.read(wait, 1)
"""
"""What the first process of a sandbox runs in place of bubblewrap's own. It sets the filter for
itself and all that it starts, leaves the code after this to a child, the solution, and ends as that
does. The 4 is SECCOMP_FILTER_FLAG_SPEC_ALLOW, with which a filter slows nothing on any kernel:
bubblewrap has no option for it. A kernel that refuses it, as gVisor's, slows nothing without it.
The whole ``ctypes`` would take three times as long to load."""


def _own_process_1() -> str:
    """:data:`_PROCESS_1` for this machine where bubblewrap would slow a solution by the filter.
    Else nothing."""
    machine = os.uname().machine
    if _isolation()['kind'] != 'bwrap' or _filter() or not (program := _one_sandbox(machine)):
        return ''
    return _PROCESS_1.format(program=program.hex(), number=_SECCOMP[machine])


_guard = ''
"""What :func:`_own_process_1` gave, if it works here: the preflight has tried."""


class _LockOn314(type(threading.RLock())):
    """An ``RLock`` for Python 3.14, where ``with`` keeps one for good if a signal handler raises
    just as it has got it, as one for an alarm may (python/cpython#148874)."""

    def __enter__(self) -> bool:
        before = self._recursion_count()
        try:
            return self.acquire()
        except BaseException:
            if self._recursion_count() > before:
                self.release()
            raise


_RLock = _LockOn314 if sys.version_info[:2] == (3, 14) else threading.RLock


def lock_over_forks() -> threading.RLock:
    """A lock for whose turn a fork waits as well. Otherwise its child could find the lock held by a
    thread that it does not have, and wait forever. A signal handler may fork while its own thread
    has the lock, so that may take it twice."""
    lock = _RLock()
    if hasattr(os, 'register_at_fork'):  # not on Windows
        os.register_at_fork(
            before=lock.acquire, after_in_parent=lock.release, after_in_child=lock.release
        )
    return lock


# No thread may take one of these locks inside of another: a fork takes all, the last one first.
_clock_lock = lock_over_forks()
"""For what the clock counts."""
_first_lock = lock_over_forks()
"""For what takes a moment: an import and each use of tempfile, as Python takes a lock of its own at
the first one, and no fork waits for that. And the end of a script's input, see :data:`_inputs`."""
_start_lock = lock_over_forks()
"""For each start of a solution or of the watcher, and each sweep. A process that is forked during
one would inherit its pipes, and whoever waits for these to close would wait for that process too. A
fork may wait long for this lock. The clock goes on meanwhile, as that takes the others later."""

_inputs: weakref.WeakSet[IO[bytes]] = weakref.WeakSet()
"""The pipes through which scripts still get their input, those that hold no more until the script
reads (see :func:`_give_input`). One comes in while :data:`_start_lock` is held, and is closed while
:data:`_first_lock` is."""


def _leave_inputs() -> None:
    """Hold none of :data:`_inputs` open in a forked process. Else a script would wait for the end
    of its input until that process has ended."""
    null = os.open(os.devnull, os.O_WRONLY)
    for pipe in _inputs:
        os.dup2(null, pipe.fileno(), inheritable=False)  # so that no other file gets its number
    os.close(null)
    _inputs.clear()  # It may close them all, and fork again when another file has that number.


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_leave_inputs)


def _popen(argv: list[str], pass_fds: Sequence[int] = (), **options: Any) -> subprocess.Popen:
    """Start *argv*, a command of :func:`_launch_argv`. What runs under bwrap stays in the one
    sandbox that it was given, by :func:`_filter` here or by :data:`_guard` in there."""
    program = _filter() if _isolation()['kind'] == 'bwrap' else b''
    if not program:
        return _start_noted(argv, pass_fds=pass_fds, **options)
    with _start_lock:
        read_end, write_end = os.pipe()
        try:
            with open(write_end, 'wb') as pipe:  # which holds far more than this
                pipe.write(program)
            at = argv.index('bwrap') + 1
            argv = [*argv[:at], '--seccomp', str(read_end), *argv[at:]]
            return subprocess.Popen(argv, pass_fds=(*pass_fds, read_end), **options)
        finally:
            os.close(read_end)


def _start_noted(argv: list[str], **options: Any) -> subprocess.Popen:
    """Start *argv*, and note that it is at work for whoever ends another (:func:`_one_by_one`)."""
    with _one_by_one() as notes:
        proc = subprocess.Popen(argv, **options)
        if notes:  # of that one, and of who has started it
            note = '-'.join(f'{pid}-{_since(pid)}' for pid in (proc.pid, os.getpid()))
            path = f'{"/".join(notes)}{note}'
            _ask(lambda: os.close(os.open(path, os.O_CREAT, 0o600)))  # The disk may be full.
    return proc


def _launchers_env() -> dict[str, str]:
    """What a solution's launcher gets of this judge's environment: where programs are. The solution
    sees that: the first process of its PID namespace is bwrap."""
    return {'PATH': _TOLD.get('PATH', os.defpath)}


def _relay(listener: socket.socket, connect: Callable[[], socket.socket]) -> None:
    """In the background, pipe each connection accepted on *listener* to a fresh connect().

    Stops accepting once *listener* is closed.
    """

    def pipe(source: socket.socket, sink: socket.socket) -> None:
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                sink.sendall(data)
        with contextlib.suppress(OSError):
            sink.shutdown(socket.SHUT_WR)

    def splice(client: socket.socket) -> None:
        with contextlib.suppress(OSError), client, connect() as upstream:
            back = threading.Thread(target=pipe, args=(upstream, client), daemon=True)
            back.start()
            pipe(client, upstream)
            back.join()

    def accept() -> None:
        with contextlib.suppress(OSError):
            while True:
                client, _ = listener.accept()
                threading.Thread(target=splice, args=(client,), daemon=True).start()

    _thread.start_new_thread(accept, ())


# Run as a prefix: the command (argv[1:]) and whatever it runs may start no processes.
_NO_FORK = (
    'import os, resource, sys; resource.setrlimit(resource.RLIMIT_NPROC, (0, 0)); '
    'os.execvp(sys.argv[1], sys.argv[1:])'
)

# Run as a prefix inside a sandbox-exec sandbox, which has no PID namespace to end with the
# run: run the command (argv[3:]) for at most argv[2] seconds (no limit if negative), write
# its exit status (124 if it ran out of time) to fd argv[1], then kill every process in the
# sandbox. The profile lets a signal reach only the same sandbox (see _macos_profile), so
# kill(-1) takes what the run started, detached or not, and nothing else. That includes
# this process, which is why the status goes to the fd first. The kill is sent only if a
# signal to the parent, which is outside the sandbox, was refused first: where nothing
# filters signals, kill(-1) would reach every process of this user. launchd refuses any
# user, so a refusal from it proves nothing. One kill is all there can be, so a process
# started in the instant it is sent can be missed; that one keeps its CPU limit.
_REAP = """
import os, signal, subprocess, sys
parent = os.getppid()
try:
    os.kill(parent, 0)
    fenced = False
except OSError as exc:
    fenced = isinstance(exc, PermissionError) and parent != 1
limit = float(sys.argv[2])
try:
    status = subprocess.call(sys.argv[3:], timeout=limit if limit >= 0 else None)
except subprocess.TimeoutExpired:
    status = 124
try:
    os.write(int(sys.argv[1]), str(status).encode())
except OSError:
    pass  # nobody is left to read it; the run is still taken down
if fenced:
    os.kill(-1, signal.SIGKILL)
"""

# Run as a prefix: say on fd argv[2] that the solution's Python is up, wait for the judge's go
# on fd argv[1] (none if the judge died first: run nothing), close both so the script never
# holds them, then exec the rest.
_STARTED = (
    'import os, sys; go, fd = int(sys.argv[1]), int(sys.argv[2]); '
    'os.write(fd, b"1"); os.close(fd); os.read(go, 1) or os._exit(1); os.close(go); '
    'os.execvp(sys.argv[3], sys.argv[3:])'
)
_EXEC = 'import os, sys; os.execv(sys.argv[1], sys.argv[1:])'

# Run in a child: bind the inherited socket (argv[1]) at argv[2] with umask 0.
_BIND_ANY_USER = (
    'import os, socket, sys; os.umask(0); socket.socket(fileno=int(sys.argv[1])).bind(sys.argv[2])'
)


@contextlib.contextmanager
def _loopback(port: int | None) -> Iterator[list[str]]:
    """Yield a command prefix that gives the solution the judge's 127.0.0.1:*port*.

    Where the solution has its own network namespace (bwrap, or a sandbox user
    with an offline namespace), the judge's loopback isn't the solution's. The
    prefix starts a forwarder there that listens on 127.0.0.1:*port* and pipes
    each connection through a Unix socket to the judge's port. Elsewhere the port
    is reachable as it is (macOS allows it in the profile), so the prefix is empty.

    Each call gets its own randomly named directory in the runtime directory, not in
    the solution-writable workdir: the judge owns it, bwrap mounts it read-only and a
    sandbox user may enter it, but the solution can't predict, create or replace
    anything there, so concurrent calls sharing a workdir can't interfere. Modes are
    set at creation or through a file descriptor, never by path, and the judge's own
    umask never changes.
    """
    spec = _isolation()
    if port is None or not (spec['kind'] == 'bwrap' or spec.get('own_network')):
        yield []
        return
    socket_dir = tempfile.mkdtemp(dir=os.path.dirname(_runtime()))
    fd = os.open(socket_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchmod(fd, 0o711)  # the solution may enter it, not list or write it
    finally:
        os.close(fd)
    path = os.path.join(socket_dir, 'loopback.sock')
    try:
        with socket.socket(socket.AF_UNIX) as listener:
            # Connecting needs write permission on the socket and the solution may be
            # another user, so it must be created 0o777. umask is process-wide, so a child
            # binds the shared socket with umask 0 rather than the judge loosening its own.
            fileno = listener.fileno()
            with _start_lock:
                subprocess.run(
                    [sys.executable, '-I', '-S', '-c', _BIND_ANY_USER, str(fileno), path],
                    pass_fds=(fileno,),
                    capture_output=True,
                    check=True,
                )
            listener.listen()
            _relay(listener, lambda: socket.create_connection(('127.0.0.1', port)))
            yield [_python(), *_runtime_argv('--forward', str(port), path)]
    finally:
        _ask(lambda: os.unlink(path))
        _ask(lambda: os.rmdir(socket_dir))


def _scratch_dir() -> str:
    """A fresh directory the solution may write in, separate from its own (read-only) file. It is
    in DEEPGYM_SCRATCH, if whoever started the judge deletes that afterwards."""
    with _first_lock:
        return tempfile.mkdtemp(prefix='deepgym_run_', dir=_TOLD.get('DEEPGYM_SCRATCH'))


@contextlib.contextmanager
def _start_signal() -> Iterator[
    tuple[list[str], tuple[int, ...], Callable[..., bool], Callable[[], None]]
]:
    """Yield a command prefix that writes to a pipe once the solution's Python is up and holds
    the solution until released, the descriptors to pass on, a check of whether it is up, which
    may wait for that, and the release.

    The hold means a judge that dies before handing the solution to its watcher (see
    :func:`_watch_group`) starts nothing: the prefix sees the go pipe close and exits.
    The script never holds the pipes, so it can't fake a launch failure. setpriv and
    unshare pass them on; sudo (a sandbox judge that isn't root) closes them, so there
    nothing is held or checked.
    """
    spec = _isolation()
    if any(os.path.basename(arg) == 'sudo' for arg in spec.get('prefix', [])):
        yield [], (), lambda wait=0.0: True, lambda: None
        return
    read_end, write_end = os.pipe()
    go_read, go_write = os.pipe()
    is_up = False

    def up(wait: float = 0.0) -> bool:
        nonlocal is_up
        if not is_up:
            with selectors.DefaultSelector() as selector:
                selector.register(read_end, selectors.EVENT_READ)
                is_up = bool(selector.select(wait)) and os.read(read_end, 1) == b'1'
        return is_up

    def release() -> None:
        os.write(go_write, b'1')

    prefix = [_python(), '-I', '-S', '-c', _guard + _STARTED, str(go_read), str(write_end)]
    try:
        yield prefix, (go_read, write_end), up, release
    finally:
        for fd in (read_end, write_end, go_read, go_write):
            os.close(fd)


_consulted = False
# The verifier read the solution's text (solution_source) while the run had time left.
_source_read = False
_preflight_passed = False
# The preflight's floor: less free space than this before the solution runs is the sandbox's.
MIN_FREE_BYTES = 16 << 20
MIN_FREE_INODES = 256


_announced = False


def _leads_to(there: int | str = 1) -> str:
    """What *there* leads to now, a descriptor of this process or a path, in the words in which the
    crash guard has noted what the host reads (DEEPGYM_STDOUT). '' if nobody can tell."""
    file = _ask(lambda: os.stat(there))
    return f'{file.st_dev} {file.st_ino}' if file else ''


def _announce() -> None:
    """Tell the host DEEPGYM_CONSULTED once, when solution code may start: a timeout or a sandbox
    death it sees after that is the solution's doing (see JudgeJob.consulted_mark). As the crash
    guard does (_dg_announce in deepgym.verifier_template), and by the same ways. If there is none,
    once is enough too: each time could end one more line in what the verifier reads."""
    global _announced
    mark = _TOLD.get('DEEPGYM_CONSULTED')
    if not mark or _announced:
        return
    way = _way_to_host()
    if way not in (None, 1):
        _ask(lambda: _tell_past(way, f'{mark}:past'.encode()))
    has_text = getattr(sys.modules.get('__main__'), '_dg_has_text', lambda: True)
    if way == 1 or _ask(has_text):
        _ask(lambda: sys.__stdout__.flush())
    if way == 1:
        # Straight to the stdout file, past any capture of sys.stdout, after what was printed.
        os.write(1, f'\n{mark}\n'.encode())
    elif _begun():
        _ask(lambda: os.write(1, b'\n'))
    _announced = True


def _is_own() -> bool:
    """Whether descriptor 1 is the verifier's own stdout, wherever that leads now (_dg_is_own in
    deepgym.verifier_template)."""
    first = _TOLD.get('DEEPGYM_FIRST')
    return first == str(os.getpid()) or _leads_to() == _leads_to(f'/proc/{first}/fd/1') != ''


def _begun() -> bool:
    """Whether a line is begun where descriptor 1 leads now (_dg_begun, which says more on it)."""
    own = _is_own()
    left_open = getattr(sys.modules.get('__main__'), '_dg_left_open', lambda: not own)()
    begun = own or left_open

    def look() -> None:
        nonlocal begun
        import fcntl  # Unix only, like the sandboxes

        mode = os.stat(1).st_mode
        if S_ISFIFO(mode) and not left_open:
            begun = own and (
                fcntl.ioctl(1, 0x541B, bytes(4)) != bytes(4)  # FIONREAD, on Linux
                or len(os.listdir(f'/proc/{_TOLD.get("DEEPGYM_FIRST")}/task')) > 1
                or bool(_others())
            )
        elif S_ISREG(mode):
            at = os.lseek(1, 0, os.SEEK_CUR) or os.stat(1).st_size
            begun = at > 0
            begun = begun and os.pread(1, 1, at - 1) != b'\n'

    _ask(look)
    return begun


def _way_to_host() -> int | str | None:
    """The descriptor of this process, or the path to one of the run's first process, that leads to
    the host (_dg_way_to_host in deepgym.verifier_template). None if there is none."""
    stdout, own, here = _TOLD.get('DEEPGYM_STDOUT'), _is_own(), _leads_to()
    if here == stdout:
        return 1
    if not stdout:  # Each descriptor that is gone would do.
        return None
    for pid in _others() if own else ():
        if [_leads_to(f'/proc/{pid}/fd/{fd}') for fd in (0, 1)] == [here, stdout]:
            return 1
    for fd in map(int, _listed('/dev/fd')):
        if _leads_to(fd) == stdout:
            return fd
    first = f'/proc/{_TOLD.get("DEEPGYM_FIRST")}/fd'
    for fd in _listed(first):
        if _leads_to(f'{first}/{fd}') == stdout:
            return f'{first}/{fd}'
    return 1 if own else None


def _others() -> list[str]:
    """The other processes that have the pipe open to which descriptor 1 leads (_dg_others)."""
    if not _ask(lambda: S_ISFIFO(os.stat(1).st_mode)):
        return []
    here, known = _leads_to(), (str(os.getpid()), _TOLD.get('DEEPGYM_FIRST'))
    return [
        pid
        for pid in _listed('/proc')
        if pid.isdigit() and pid not in known
        if any(_leads_to(f'/proc/{pid}/fd/{fd}') == here for fd in _listed(f'/proc/{pid}/fd'))
    ]


def _listed(folder: str) -> list[str]:
    """What is in *folder*. Nothing if the system does not tell."""
    return _ask(lambda: os.listdir(folder)) or []


def _tell_past(way: int | str, told: bytes) -> None:
    """Write *told* to the host by *way*, another one than descriptor 1."""
    if isinstance(way, int):
        os.write(way, told)
        return
    fd = os.open(way, os.O_WRONLY | os.O_APPEND | os.O_NONBLOCK | os.O_NOCTTY)
    try:
        os.set_blocking(fd, True)  # It may be full, but somebody reads it.
        os.write(fd, told)
    finally:
        os.close(fd)


def _fill_standard_files() -> None:
    """Let a standard file that the verifier has closed lead to ``/dev/null``. Otherwise a pipe of
    ours could get its number, and whatever is still printed there would go into it."""
    while (null := os.open(os.devnull, os.O_RDWR)) < 3:
        pass
    os.close(null)


def _say(line: str) -> None:
    """Write *line* to the judge's stderr, which the run's result holds. It is left out if the
    verifier has closed that: a print would raise an error, or fail again as the verifier ends."""
    _ask(lambda: os.write(2, f'{line}\n'.encode()))


_told_kept: set[str] = set()


def _tell_kept(name: str) -> None:
    """Say that the attribute *name*, which the verifier has set on an object of the solution, stays
    on this side. Once for each name, and only where the host reads it: in a file or a pipe of the
    verifier's own, the line could change the verdict."""
    if name not in _told_kept and _leads_to(2) == _TOLD.get('DEEPGYM_STDERR'):
        _told_kept.add(name)
        said = f'Attribute {name!r} was set in the verifier only'
        _say(f"{said}: the solution's own object does not get it.")


def consulted() -> bool:
    """Whether solution code has started in this verifier; from then on a verifier crash
    is the solution's failure (see deepgym.verifier_template.guard_crashes)."""
    return _consulted


def made_after_a_cut(error: SolutionError) -> bool:
    """Whether this process made *error* itself, and the solution had been cut off before that in
    another process of the verifier (see :data:`_cut_off`)."""
    process, made = error._made
    cuts = _notes_of_others('cut-off').values() if process == os.getpid() else ()
    return any(cut.st_mtime <= made for cut in cuts)


_NO_NAMESPACE = re.compile(
    'bwrap: (Creating new namespace failed|unshare user ns).*(ENOSPC|No space left on device)'
)
"""What bubblewrap says if the kernel gives it no namespace. Of a full disk it says other things."""
_NOT_ALONE = 'bwrap: loopback: Failed RTM_NEWADDR: No such file or directory'
"""What it says in gVisor if another sandbox starts at the same moment. Each asks for its network
under one number, which all namespaces there share. So a process of the container, or code of a
solution, can also hold it for good."""
_NAMESPACE_GUIDE = (
    'https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md'
    '#right-answers-that-score-0-after-some-minutes'
)


def _launch_failure(reason: str, said: bytes = b'') -> BaseException:
    """Return the error for the judge failing to start the solution, as the module says.

    Before any solution code has run, the machine failed: :class:`LaunchError`. After, the
    solution may be why (a full disk, processes it used up): :class:`SolutionError`. But what
    the launcher *said* can show that it was not. No solution code ran in that process, so none
    can have written it.
    """
    if words := said.decode('utf-8', 'replace').strip():
        reason = f'{reason}: {words}'
    if _NO_NAMESPACE.search(words):
        return NoNamespaceError(
            'could not start the solution: the kernel has no namespace left for its sandbox. It '
            f'frees them late, so run fewer at once, or see {_NAMESPACE_GUIDE} ({reason})'
        )
    if _NOT_ALONE in words:
        return NoNamespaceError(f'could not start the solution: no network for it ({reason})')
    if _consulted:
        return _not_started_again(f'could not start the solution again: {reason}')
    return LaunchError(f'could not start the solution: {reason}')


def _not_started_again(reason: str) -> SolutionError:
    """The error of a start that fails when solution code has run before."""
    error = SolutionError(reason)
    error._excused = True
    return error


_Started = TypeVar('_Started')


_ONE_MORE_START_S = 0.2
"""Seconds that must be left for one more start. Without them it would end as one that was too slow,
which is laid at the solution's door once its code has run."""


def _until_it_starts(start: Callable[[], _Started]) -> _Started:
    """What *start* gives, which starts a solution. While the kernel has no namespace for its
    sandbox, do it again after a pause: no line of the solution has run, so the run's deadline is
    put off by all that time. If bubblewrap was not alone (see :data:`_NOT_ALONE`), do it again at
    once, and from then on give each sandbox its network, so that it cannot happen again.

    Raises:
        NoNamespaceError: If it cannot be put off that long.
        SolutionError: If it cannot, and the solution may have used them up: solution code has run,
            and on this machine nothing keeps it from making some (see :func:`_popen`).
    """
    global _makes_network
    pause = 0.05
    while True:
        began, by_bwrap = time.time(), not _makes_network
        try:
            return start()
        except NoNamespaceError as exc:
            _clock.leave_out(began)
            if by_bwrap and _NOT_ALONE in str(exc):
                _makes_network = True
                continue
            # Each one waits longer than the last, and no two alike: many runs may wait here.
            pause = min(1.0, 2 * pause) * (0.5 + os.urandom(1)[0] / 255)
            if _put_off() + pause + _ONE_MORE_START_S > _stretch():
                if _consulted and not _filter() and not _guard:
                    raise _not_started_again(str(exc)) from exc
                raise
        time.sleep(pause)
        _clock.leave_out(began)


@contextlib.contextmanager
def _launching() -> Iterator[None]:
    """Turn the judge's own errors while starting the solution into :func:`_launch_failure`.

    That is OS and subprocess errors and RuntimeError (a thread that can't start); no
    solution code runs inside. A write that finds the disk full (ENOSPC, for want of space
    or inodes) before any solution code has run is :class:`SandboxFullError`.
    """
    try:
        yield
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if _by_a_handler(exc):
            raise
        if not _consulted and getattr(exc, 'errno', None) == errno.ENOSPC:
            raise SandboxFullError(str(exc)) from exc
        raise _launch_failure(str(exc)) from exc


def _preflight() -> None:
    """Check, once and before any solution code runs, that the sandbox can host it.

    There must be free disk and inodes where runs write, and the isolation launcher (sudo,
    setpriv, bwrap, sandbox-exec) must start an empty program from a fresh directory:
    starting the launcher doesn't prove it can start code. Run inside :func:`_launching`,
    so a failure is the sandbox's; exhaustion after this is the solution's.

    Raises:
        SandboxFullError: If space or inodes are short.
        LaunchError: If the launcher can't start code (see :func:`_launch_failure`).
        subprocess.TimeoutExpired: If the launcher doesn't finish in time.
    """
    global _guard, _preflight_passed
    if _preflight_passed:
        return
    try:
        workdir = _scratch_dir()
    except OSError:
        # On a full disk tempfile reports no usable directory (ENOENT), dropping the ENOSPC
        # each candidate gave; its first candidate is TMPDIR, or /tmp.
        _check_room(os.environ.get('TMPDIR') or '/tmp')
        raise
    _check_room(workdir)
    for guard in dict.fromkeys((_own_process_1(), '')):
        empty = [_python(), '-I', '-S', '-c', f'{guard}pass']
        probe = _start_noted(
            _launch_argv(empty, workdir, as_process_1=bool(guard)),
            cwd=workdir,
            env=_launchers_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _, said = probe.communicate(timeout=_left_to_start())
        except BaseException:
            _kill(probe)  # with all that it has started, which would wait for it for ever
            raise
        error = said.decode('utf-8', 'replace').rstrip()
        if probe.returncode == 0 or _NO_NAMESPACE.search(error) or _NOT_ALONE in error:
            break
    if probe.returncode != 0:
        if probe.returncode == 127 and _isolation()['kind'] == 'bwrap':
            error += (
                '. The local sandbox does not have the Python that runs DeepGym at that path. '
                'Install DeepGym in an environment that `/usr/bin/python3 -m venv` makes'
            )
        raise _launch_failure(f'the isolation launcher exited {probe.returncode}', error.encode())
    _guard, _preflight_passed = guard, True


def _check_room(path: str) -> None:
    """Raise :class:`SandboxFullError` if *path*'s file system has less free space or
    inodes than the preflight's floor. One that reports no inode counts at all (f_files 0)
    has no inode limit."""
    disk = os.statvfs(path)
    free_bytes = disk.f_bavail * disk.f_frsize
    if free_bytes < MIN_FREE_BYTES or (disk.f_files and disk.f_favail < MIN_FREE_INODES):
        raise SandboxFullError(f'only {free_bytes} bytes and {disk.f_favail} inodes free')


def _kill_group(group: int, *, alone: bool = False) -> None:
    """Kill every process in process group *group*: an isolated solution and its children. With a
    sandbox user, what it has left behind ends too, unless it is to end *alone*."""
    _sweep_solver_user(group, alone=alone)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGKILL)


def _sweep_solver_user(*ended: int, alone: bool = False) -> None:
    """With a sandbox user, kill all that is left of the solutions whose processes were *ended*, not
    just their groups: children that call setsid() would otherwise outlive the call and could tamper
    with files the judge reads next.

    That is every process of the user, all at one moment. But if other solutions are at work, it is
    each one that neither is in their sessions nor was started from there. No process can join a
    session, so none can hide there. If they are to end *alone*, it is only their groups.
    """
    spec = _isolation()
    if spec['kind'] != 'user':
        return
    with _one_by_one() as notes:
        others = _others_at_work(notes, ended)
        whom = ' '.join(f'-{group}' for group in ended) if alone else '-1'
        kill = ['bash', '-c', f'kill -9 {whom}']
        if others and not alone:
            kill = [_python(), '-I', '-S', '-c', _KILL_ALL_BUT, str(_KILL_S), *others]
        env = _launchers_env()  # The rest of the judge's variables are its alone.
        # Its input is the file with the lock, which so stays locked until it has ended. Perhaps
        # nobody waits for it by then: this process was killed, or cut off by the verifier's alarm.
        # Then it goes on. subprocess.run would end it, or fail to as it is another user's.
        with subprocess.Popen(
            [*spec['prefix'], *kill],
            stdin=_in_line(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        ):
            pass


_KILL_S = 5
"""Seconds that :data:`_KILL_ALL_BUT` takes at most, if processes fork faster than it kills them.
What is left then ends with all others, once no other solution is at work."""
_KILL_ALL_BUT = """
import os, sys, time
until, spared = time.monotonic() + float(sys.argv[1]), {*map(int, sys.argv[2:])}
met = {os.getpid()}
def at_work(pid):  # in one of these sessions, or started from there
    try:
        while pid > 1 and os.getsid(pid) not in spared:
            with open(f'/proc/{pid}/stat', 'rb') as file:
                pid = int(file.read().rpartition(b')')[2].split()[1])
    except OSError:  # it has ended, or one that it comes from has, or may not be read
        return False
    return pid > 1
def meet(pid):
    try:
        if pid in met:
            return False
        os.kill(pid, 0)
        if at_work(pid):
            return False
        os.kill(pid, 9)
    except PermissionError:  # another user's
        return False
    except ProcessLookupError:  # it has ended, and may have started one that is not in the list
        pass
    met.add(pid)
    return True
while any([meet(int(pid)) for pid in reversed(os.listdir('/proc')) if pid.isdigit()]):
    if time.monotonic() > until:
        break
"""
"""Kill each process of this user, but for those in the sessions given and what they have started,
round by round, until a whole round meets no new one. If one forks on, each next one must be met
before it forks too. So the newest comes first, and another user's costs no look into /proc."""


@contextlib.contextmanager
def _one_by_one() -> Iterator[tuple[str, str] | None]:
    """With a sandbox user, hold back whoever starts or ends a solution meanwhile, in any thread or
    process of the verifier. Yield the notes that name the process of each one at work. Without a
    folder for them, whoever ends one ends all. In any other sandbox none has to know of the others.
    """
    notes = _notes('at-work') if _isolation()['kind'] == 'user' else None
    with _start_lock, contextlib.ExitStack() as stack:
        yield notes if notes and _ask(lambda: _lock(notes[0], stack)) else None


_line: list[weakref.ref[IO[bytes]]] = []
"""The file whose lock this process has or waits for. That is not kept here: if an alarm of the
verifier comes before it is closed, it has to go with the exception."""
_may_wait = True
"""Whether it may wait for the lock, see :func:`_leave_line`."""


def _in_line() -> IO[bytes] | None:
    """That file, if a thread is in :func:`_one_by_one`."""
    return next((file for line in _line if (file := line()) and not file.closed), None)


def _lock(folder: str, until: contextlib.ExitStack) -> bool:
    """Wait for the lock in *folder*, and hold it *until* that ends.

    A signal handler of the verifier may go off at any moment of that, and come here too. It takes
    the same file, as by another one it would wait for its own thread.
    """
    global _may_wait
    import fcntl  # Unix only, like the sandboxes

    if not (file := _in_line()):
        private = functools.partial(os.open, mode=0o600)
        file = until.enter_context(open(f'{folder}/.in-line', 'w+b', 0, opener=private))
        _line[:] = [weakref.ref(file)]
        # A process that was forked before that line holds it too, so closing is not enough. But if
        # this is cut off, a sweep may still be at work.
        until.push(lambda cut_off, *_: None if cut_off else fcntl.flock(file, fcntl.LOCK_UN))
    try:
        fcntl.flock(file, fcntl.LOCK_EX if _may_wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        _may_wait = True
    except BlockingIOError:
        pass
    return True


def _leave_line() -> None:
    """In a process that such a handler forks: hold nobody back. If its parent has the lock, wait
    for nobody until that was free once, as the parent may wait for this process meanwhile."""
    global _may_wait
    if file := _in_line():
        import fcntl

        with file, contextlib.suppress(BlockingIOError):  # Another process has it.
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _may_wait = False


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_leave_line)


def _others_at_work(notes: tuple[str, str] | None, ended: Collection[int]) -> list[str]:
    """The processes of the solutions at work, by *notes*, but for those *ended*. Forget these, and
    each one that is gone, or whose process of the verifier is: nobody else can use it."""
    others = []
    folder, run = notes or ('', '')
    for name in _ask(lambda: os.listdir(folder)) or ():
        if not name.startswith(run):
            continue
        pid, since, starter, began = name[len(run) :].split('-')
        at_work = _is_there(int(pid), since) and _runs(int(starter), began)
        if int(pid) in ended or not at_work:
            _ask(functools.partial(os.unlink, f'{folder}/{name}'))
        else:
            others.append(pid)
    return others


def _is_there(pid: int, since: str) -> bool:
    """Whether the process *pid* that began at *since* still is. Its number has to do if /proc hides
    that moment, as it may for a process of another user."""
    is_there = _ask(lambda: os.getsid(pid)) is not None
    return is_there and (not since or _since(pid) in ('', since))


def _runs(pid: int, since: str) -> bool:
    """Whether that process of the verifier still does. One that has ended is there as a zombie
    until its parent has waited for it."""
    return _is_there(pid, since) and _ask(lambda: _stat(str(pid))[0]) not in ('Z', 'X')


def _since(pid: int) -> str:
    """When process *pid* began, which tells it from a later one of that number."""
    return _ask(lambda: _stat(str(pid))[19]) or ''


def _kill(proc: subprocess.Popen, *, alone: bool = False) -> None:
    """Kill an isolated process as :func:`_kill_group` does, and reap it."""
    _kill_group(proc.pid, alone=alone)
    _ask(proc.kill)
    _ask(lambda: proc.wait(timeout=5))


def _wait_for_the_rest(process_1: tuple[int, str] | None) -> None:
    """Wait until nothing runs any more in the sandbox whose first process is *process_1*, for 5
    seconds at most. The system ends all in there once bwrap has ended and that process gets a CPU.
    If this takes longer than a glance, what is left is ended here."""
    if process_1 is None:
        return
    (first, since), end = process_1, time.monotonic() + 5
    with _pidfd(first) as fd:
        if (fd is not None and _has_ended(fd, _GLANCE_S)) or not _is_there(first, since):
            return
        if fd is None or not since:  # Who comes from that process can't be told for sure.
            while _ask(lambda: _children(first)) and time.monotonic() < end:
                time.sleep(0.001)
            return
        told, wait = {first: since}, 0.0
        ended: set[int] = set()
        while not _has_ended(fd, wait) and time.monotonic() < end:
            before = len(told) + len(ended)
            if not _end_all_from(first, told, ended):
                return
            wait = 0.0 if len(told) + len(ended) > before else 0.001


def _end_all_from(first: int, told: dict[int, str], ended: set[int]) -> bool:
    """End each process that comes from *first*, the first one of a sandbox, and say whether some
    had not *ended* before. If all had, nobody runs in there: whoever loses its parent becomes a
    child of the first process. *told* has those that were told to end, and when each began.

    A number may be given to another process at any moment, a descriptor never is. So this takes a
    descriptor and then looks whose child that is. It has to be one of those in *told*.
    """
    some, left = False, _all_children(first)
    while left:
        # The newest first: one that starts its next and ends goes on behind many that have ended.
        if (pid := left.pop()) in ended:
            continue
        some = True
        with _pidfd(pid) as fd:
            if fd is None:
                continue
            if _has_ended(fd):
                ended.add(pid)
            elif stat := _ask(functools.partial(_stat, str(pid))):
                parent, since = int(stat[1]), stat[19]
                is_its = parent in told and told[parent] == _since(parent)
                if is_its and told.get(pid) != since:
                    left += _all_children(pid)  # before it ends, as they get another parent then
                    _ask(functools.partial(signal.pidfd_send_signal, fd, signal.SIGKILL))
                    told[pid] = since
    return some


def _all_children(process: int) -> list[int]:
    """The processes that any thread of *process* has started."""
    threads = _ask(lambda: os.listdir(f'/proc/{process}/task')) or ()
    each = (_ask(functools.partial(_children, process, thread)) or () for thread in threads)
    return [*itertools.chain.from_iterable(each)]


@contextlib.contextmanager
def _pidfd(pid: int) -> Iterator[int | None]:
    """Yield a descriptor of process *pid*. None if that has ended, on macOS, before Python 3.9 or
    Linux 5.3, or with too many files open."""
    fd = _ask(lambda: os.pidfd_open(pid))
    try:
        yield fd
    finally:
        if fd is not None:
            os.close(fd)


def _has_ended(fd: int, wait: float = 0.0) -> bool:
    """Whether the process of the descriptor *fd* has ended, or does within *wait* seconds."""
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return bool(poll.poll(max(0.0, wait) * 1000))


def _process_1(launcher: int) -> tuple[int, str] | None:
    """The first process of the sandbox that *launcher* has made, while both run, and when it began
    (:func:`_since`). None if that is not bwrap, or if the system does not tell."""
    if _isolation()['kind'] != 'bwrap':
        return None
    first = _ask(lambda: _children(launcher)[0])
    return (first, _since(first)) if first else None


_watcher: subprocess.Popen | None = None


def _start_watcher() -> None:
    """Start this judge's watcher (see :func:`_watch`) once, before its first solution."""
    global _watcher
    if _watcher is not None:
        return
    # What _sweep_solver_user needs. The rest of the judge's variables are its alone.
    needs = 'DEEPGYM_ISOLATION', 'DEEPGYM_PYTHON', 'DEEPGYM_NOTES', 'DEEPGYM_BEGAN'
    env = {**_launchers_env(), **{name: _TOLD[name] for name in needs if name in _TOLD}}
    with _start_lock:  # Threads may have their first solutions at once.
        if _watcher is None:
            _watcher = subprocess.Popen(
                [sys.executable, *_runtime_argv('--watch')],
                bufsize=0,  # A buffer has a lock too, and a forked process could find it held.
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
            atexit.register(_stop_watcher)
            atexit.register(_end_modules)  # before that: the last one registered runs first


def _stop_watcher() -> None:
    """At the judge's own exit, let the watcher finish first, so its sweep of a sandbox
    user never lands on the next grade's solution."""
    if _watcher is None:
        return
    with contextlib.suppress(OSError):
        _watcher.stdin.close()
    with contextlib.suppress(subprocess.TimeoutExpired):
        _watcher.wait(timeout=10)


def _watch_group(group: int) -> None:
    """Have the watcher kill process group *group* (a solution just started) if this judge
    ends without doing so itself: killed by its host, say.

    Raises:
        OSError: If the watcher can't be told (it died, say).
    """
    _watcher.stdin.write(f'{group}\n'.encode())


# ---------------------------------------------------------------------------
# Time limits
# ---------------------------------------------------------------------------

_LOOK_S = 0.1
"""Seconds between two looks at the whole machine, or more if that costs over 1% of a CPU."""
_GLANCE_S = 0.025
"""The same for a glance at the solutions alone. In a crowd a small script lives for 0.2 s, and what
it waits after the last glance that meets it is told of nobody."""
_STEADY_GLANCE_S = 0.3
"""The same at most for a solution that has wanted a CPU at every look, or at none: a twentieth of
that time. With 100 of them at once a glance each 25 ms would take 7% of the machine."""
_MOST_THREADS = 300
"""How many threads of the judge and its solutions a look takes in, which costs about 10 ms of a
CPU. A solution that starts them by the hundred leaves the judge little of one, so it would take
long to look at them all, and to end them."""
_MOST_PROCESSES = 3000
"""How many processes in the judge's control group it takes in, for about 50 ms."""
_ALONE = 3
"""How many processes a solution has at most that has started none: Python and two of bubblewrap."""
_GOES_ON = 2.0**31 - 1
"""The end of a call that goes on, by the machine's own clock: no machine runs for so long, and any
file system can keep it as the time of a note."""


class _Solution(NamedTuple):
    """What the system tells of a solution."""

    waited: dict[int, float]
    """The seconds for which each of its threads has waited for a CPU."""
    wants: bool
    """Whether one of them wants a CPU now."""
    share: float = 1.0
    """How much of what they wait counts."""
    ran: dict[int, float] = {}
    """The CPU seconds that each of them has used."""
    thread: str = ''
    """One that wants a CPU, as /proc names it."""


class _Usage(NamedTuple):
    """What the system tells at one moment, most of it in CPU seconds."""

    at: float
    """The moment, by the machine's own clock."""
    group: float
    """What all programs in the judge's control group have used, also those that have ended."""
    machine: float
    """What all programs on the machine have used, and what the host of a virtual one has taken."""
    solutions: dict[int, _Solution]
    """The judge's solutions, by the process that each was started as."""
    alone: bool = True
    """Whether none of the judge's solutions was seen to have started a process."""
    ran: dict[int, float] = {}
    """What each process in the judge's control group has used."""
    ended: dict[int, float] = {}
    """What the children of each of those had used when they ended."""
    cases: dict[int, int | None] = {}
    """Which of those are known to be of the run. For one of a solution, the process that this was
    started as, and None for one of the verifier's own."""
    asked: dict[int, float] = {}
    """Until when the solutions of the verifier's other processes were in a call (see
    :attr:`_Meter.call`), each by the process that it was started as."""
    throttled: float = 0.0
    """What the CPU limit of the judge's container kept from all programs in it. While they want
    eight CPUs at once, that grows by up to eight seconds in each. So it says how much of a wait can
    be due to the limit, and never how long anybody has waited."""


class _Wait:
    """How long a solution, or some solution of the run, wanted a CPU and had none."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.used = self.others = self.throttled = 0.0
        """CPU seconds of all that counts as its own work, those of all other programs, and those
        that the container's limit kept from all."""
        self._seen = 0.0
        """What it has waited since the last look at the whole machine."""

    def add(self, waited: float) -> None:
        self._seen += waited

    def settle(
        self, free: float, used: float = 0.0, others: float = 0.0, throttled: float = 0.0
    ) -> None:
        """Count what it has waited since the last look at the whole machine, but no more than
        *free*. It *used* so many CPU seconds meanwhile, the *others* so many, and the container's
        limit kept so many from all."""
        self.seconds += min(self._seen, max(0.0, free))
        self.used += used
        self.others += others
        self.throttled += throttled
        self._seen = 0.0

    def told(self) -> tuple[float, ...]:
        """All that it holds now."""
        return self.seconds, self.used, self.others, self.throttled

    def counted(self, then: Iterable[float] = (0.0,) * 4) -> float:
        """The seconds that count of those since *then*, when it held so much: only as many as
        others used a CPU for, or the container's limit kept one from it."""
        seconds, _, others, throttled = map(operator.sub, self.told(), then)
        return max(0.0, min(seconds, others + throttled))

    def by_limit(self, then: Iterable[float] = (0.0,) * 4) -> bool:
        """Whether that was due to the container's limit rather than to others."""
        _, _, others, throttled = map(operator.sub, self.told(), then)
        return throttled > max(0.0, others)  # the system's numbers may come to less than nothing


class _Clock:
    """How long this run's solutions could not work for want of a CPU that others had. No limit
    counts that, so a busy machine takes nothing from an answer.

    While no solution can work, the run does not count the start of one, nor what the judge waited
    for a CPU before the first. In a crowd most of a start is waiting too, for a lock of the system
    that others hold. As soon as another process of the verifier has a solution, a start counts.

    A solution waited while one of its threads wanted a CPU, but only as far as it used none itself
    and others used one. Those are other programs, the verifier's other processes, and each solution
    of the run that is in a call at the same time. So each of several cases at once has its whole
    limit. All else that the run does counts as the work of each solution. So an answer gets no more
    by sleeping, by starting processes or by keeping the machine busy itself. While the system does
    not tell all of that, or it would be too much for a look, nothing has waited.

    Nobody uses the CPUs that the limit of a container keeps from all who are in it, or that the
    host takes from a virtual machine. The system tells of both, so these count as used by others.
    An answer that gets itself throttled gains no CPU time by that: what it used is no waiting.

    The run waited while one of its solutions did, but not as long as its CPUs need for what all of
    them do. On macOS nobody tells of the solutions of the verifier's other processes, so there
    these count as other programs.

    Each process of the verifier has a clock of its own. These tell each other what they have
    counted, so that the run is not over for one while it goes on for another.
    """

    def __init__(self) -> None:
        self.reported = False
        """Whether one has reported in."""
        self.over = False
        """Whether the run was found to be out of time."""
        self._waited: float | None = None
        """How long the judge had waited for a CPU when it began to start the first one."""
        self._idle = self._left_until = 0.0
        """How many seconds since then were left out, and until when: each counts once."""
        self._elsewhere = self._noted = 0.0
        """How many seconds more the clocks of other processes had counted, each time that one was
        ahead, and what this one has told them."""
        self._since: float | None = None
        """Since when one is being started now and none can work."""
        self.meters: dict[int, _Meter] = {}
        """Those of the solutions that run now, by their processes."""
        self._ended = False
        """Whether one of these has ended since the last look at the whole machine."""
        self.wait = _Wait()
        """That of the run."""
        self.told: _Usage | None = None
        self._looks = 0.0
        """CPU seconds that this look has cost, and the glances since. They count as the work of
        others, as no solution has asked for them."""
        self._alone = True
        self._due = self._glance_due = 0.0
        self._lock = _clock_lock

    def starts(self) -> None:
        """Take note that a solution is about to be started."""
        with self._lock:
            if self._waited is None:
                self._waited = self._without_work()
                self._agree()
            if self._since is None and not (self.reported and self._may_work()):
                self._since = time.time()

    def enter(self, root: int, meter: _Meter) -> None:
        """Take note of the solution of *meter*, whose process is *root*."""
        with self._lock:
            self.meters[root] = meter

    def started(self, meter: _Meter) -> None:
        """Take note that the solution of *meter* has reported in, so its code may run now."""
        _note_report()
        meter.process_1 = _process_1(meter.root)
        with self._lock:
            meter.works = True
            if self._since is None:
                return
            self._end_idling()
            for each in self.meters.values():
                each.at = time.monotonic()  # what it has waited until now is in that time
            if self.reported:
                self._glance()
            else:
                self.reported = True
                self._look()

    def ended(self, root: int) -> None:
        """Forget the solution whose process was *root*, a number that may be used again."""
        with self._lock:
            self.meters.pop(root, None)
            self._ended = True
            if self._since is not None and not self.meters:  # it never came to work
                self._end_idling()

    def leave_out(self, since: float) -> None:
        """Do not count the time *since* then, whoever was at work."""
        with self._lock:
            now = time.time()
            self._idle += self._not_yet_out(since, now)
            self._left_until = now

    def _end_idling(self) -> None:
        until = _reported_elsewhere() or time.time()
        self._idle += self._not_yet_out(self._since, until)
        self._left_until, self._since = max(self._left_until, until), None

    def _not_yet_out(self, since: float | None, until: float) -> float:
        if since is None:  # A signal handler has started one meanwhile, which left it all out.
            return 0.0
        return max(0.0, until - max(since, self._left_until))

    def _may_work(self) -> bool:
        """Whether a solution that was started before may be at work, or what it has left behind."""
        spec = _isolation()
        return any(meter.works for meter in self.meters.values()) or (
            spec['kind'] == 'none' and not spec.get('no_fork')
        )

    @property
    def idles(self) -> bool:
        """Whether a solution is being started while none can work."""
        return self._since is not None and _reported_elsewhere() is None

    def _without_work(self) -> float:
        """Seconds so far in which no solution could work and one was started, or was not yet for
        want of a CPU."""
        waited = self._waited
        if waited is None:
            waited = _judge_waited() if _reported_elsewhere() is None else 0.0
        if self._since is None:
            return waited + self._idle
        until = _reported_elsewhere() or time.time()
        return waited + self._idle + self._not_yet_out(self._since, until)

    def put_off(self) -> float:
        """Seconds so far that the run does not count."""
        with self._lock:  # a solution of another thread may report in meanwhile
            return self._elsewhere + self._without_work() + self.wait.counted()

    def _agree(self) -> None:
        """Go on from the clock of another process if that is ahead, or else tell the others. Only
        when this one has nothing left to count, as after a look: theirs may hold that already."""
        known, mine = min(_put_off_elsewhere(), _stretch()), min(self.put_off(), _stretch())
        if known > mine:
            self._elsewhere += known - mine
        elif mine > self._noted:
            _note_put_off(mine)
            self._noted = mine

    def pause(self) -> float:
        """Seconds until the next look or glance is due."""
        return min(self._due, self._glance_due) - time.monotonic()

    def look(self, *, at_once: bool = False) -> float:
        """Take in what the system tells now, unless it has told a moment ago. Return until when all
        is counted: until the last look at the whole machine, or until now if that told nothing."""
        with self._lock:
            if at_once and not self.reported:  # Only other processes have something to tell yet.
                self._agree()
            if self.reported and (at_once or (self.meters and self._since is None)):
                if at_once or time.monotonic() >= self._due:
                    self._look()
                elif time.monotonic() >= self._glance_due:
                    self._glance()
            return self.told.at if self.told else time.monotonic()

    def _look(self) -> None:
        """Look at the whole machine, and count what the solutions have waited since the last time
        as far as others were at work."""
        began, was, meters = time.thread_time(), self.told, self.meters.copy()
        self.told = _usage(meters, was.ran if was else ())
        if self.told and self._since is None:
            self._see(self.told.at, self.told.solutions, meters)
        if was and self.told:
            self._settle(was, self.told, meters)
        else:  # without a look before this one nobody knows what others did
            self.wait.settle(free=0.0)
            for meter in meters.values():
                meter.wait.settle(free=0.0)
                meter.at = time.monotonic()
        self._agree()
        self._looks = cost = time.thread_time() - began
        self._due = _next_look(_LOOK_S, cost)
        self._plan_glance(0.0)

    def _glance(self) -> None:
        """See only the solutions. In a crowd a look at the whole machine costs so much that the
        next one is a second away, and an answer that slept meanwhile has not waited."""
        began, meters = time.thread_time(), self.meters.copy()
        asked = {root: meter.thread for root, meter in meters.items() if not meter.rests}
        if solutions := _solutions(asked):
            self._see(time.monotonic(), solutions, meters)
        self._looks += (cost := time.thread_time() - began)
        self._plan_glance(cost)

    def _plan_glance(self, cost: float) -> None:
        steady = min((meter.steadily() for meter in self.meters.values()), default=0.0)
        pause = min(_STEADY_GLANCE_S, max(_GLANCE_S, steady / 20))
        # Where every limit goes by the clock there is nothing to see.
        self._glance_due = _next_look(pause, cost) if _stretch() else math.inf

    def _see(self, now: float, solutions: dict[int, _Solution], meters: dict[int, _Meter]) -> None:
        waited = (meters[root].see(now, told) for root, told in solutions.items())
        self.wait.add(max(waited, default=0.0))

    def _settle(self, was: _Usage, now: _Usage, meters: dict[int, _Meter]) -> None:
        """Count what the solutions have waited between two looks, by what CPUs did meanwhile."""
        judge, run, groups = os.getpid(), {**was.cases, **now.cases}, collections.defaultdict(set)
        for pid, root in run.items():
            # What a solution did that has ended is told of the process that had started it.
            groups[root if root in now.cases else None].add(pid)
        did = collections.Counter({root: _did(was, now, group) for root, group in groups.items()})
        # The verifier's other processes count as other programs, and so do the looks of this one.
        verifier = {pid: used for pid, used in now.ran.items() if run.get(pid, pid) is None}
        itself = now.ran.get(judge, 0.0) - was.ran.get(judge, 0.0) - self._looks
        did[None] -= (others := _more(was.ran, verifier) - itself)
        others += _did(was, now, (was.ran.keys() | now.ran.keys()) - run.keys())
        used = left = max(0.0, now.group - was.group - others)
        # But of some it is told of nobody, such as what bubblewrap ends. An answer that was never
        # seen to start a process is not to blame for that.
        self._alone &= now.alone
        if self._alone and was.ran.keys() != now.ran.keys():
            used = min(used, sum(did.values()))
        passed, machine = now.at - was.at, now.machine - was.machine - (left - used)
        throttled = now.throttled - was.throttled

        # What the run did counts as the work of each solution, unless it is known to be that of
        # another one that was in a call meanwhile, or that has ended. So what a solution waits for
        # a CPU that such another one has does not count for it. The run counts the work of both.
        ended, gone = did[None] - itself, {*was.cases.values()} - now.cases.keys() - {None}
        if not (gone or self._ended or _isolation().get('uid') is None):
            ended = 0.0  # In a sandbox any of them may have started a program that has ended.
        self._ended = False
        mine = {root: meter.call[1] for root, meter in meters.items() if meter.judge == judge}
        asked = {**now.asked, **mine}
        for root, meter in meters.items():
            since = max(was.at, meter.call[0])
            theirs = [did[one] for one, until in asked.items() if until > since and one != root]
            own = max(did[root], used - ended - sum(theirs))
            meter.wait.settle(passed - own, own, machine - own, throttled)
        # And the run takes as long as its CPUs need for all that, or as this process does for its
        # own cases if that is longer. The others go by theirs, and tell of it.
        own = used - sum(did[root] for root, until in now.asked.items() if until > was.at)
        at_once = max(1, sum(until > was.at for until in mine.values()))
        needed = max(used / max(1.0, _cpus()), own / at_once)
        self.wait.settle(passed - needed, used, machine - used, throttled)


def _next_look(pause: float, cost: float) -> float:
    """When to look again, about a *pause* after a look that took *cost* seconds of CPU time: looks
    may use 1% of a CPU. An answer can't foresee when that is, or it could hide what it does."""
    return time.monotonic() + max(pause * (0.5 + os.urandom(1)[0] / 255), 100 * cost)


_CPU_QUOTA = '/sys/fs/cgroup/cpu.max'
"""What Linux tells a container of its limit, as ``docker run --cpus`` sets one: the time that it
may use in each period, or ``max``."""


def _cpus() -> float:
    """How many CPUs this process may use: how many it may run on, or its container's limit."""

    def limit() -> float:
        used, period = map(int, _read(_CPU_QUOTA).split())
        return used / period

    usable = getattr(os, 'sched_getaffinity', None)  # not on macOS
    cpus = len(usable(0)) if usable else os.cpu_count() or 1
    return min(cpus, _ask(limit) or cpus)  # None in no container, or in one without a limit


def _more(was: dict[int, float], now: dict[int, float]) -> float:
    """What the processes of *now* have used since *was*."""
    return sum(used - was.get(pid, 0.0) for pid, used in now.items())


def _did(was: _Usage, now: _Usage, some: set[int]) -> float:
    """What *some* of the processes that these two looks tell of did between them."""
    there = {pid: used for pid, used in now.ran.items() if pid in some}
    ended = {pid: now.ended[pid] for pid in there}
    # What a program had used when it ended is told of its parent then.
    known = sum(was.ran[pid] + was.ended[pid] for pid in some & was.ran.keys() - there.keys())
    return _more(was.ran, there) + max(0.0, _more(was.ended, ended) - known)


def _longest(was: dict[int, float], now: dict[int, float]) -> float:
    """What the thread has waited since then that has waited most."""
    return max((waited - was.get(thread, 0.0) for thread, waited in now.items()), default=0.0)


_clock = _Clock()


class _Meter:
    """The time limits of the solution whose process is *root*, which was just started."""

    def __init__(self, root: int) -> None:
        self.root = root
        self.works = False
        """Whether it has reported in, so its code may run."""
        self.process_1: tuple[int, str] | None = None
        """What :func:`_process_1` told when it reported in. All that the solution leaves behind
        ends with that process."""
        self.wait = _Wait()
        self.judge = os.getpid()
        """The process that has started it. One that this forks has a copy of the meter."""
        self.call = time.monotonic(), _GOES_ON
        """When its last call began and ended, by the machine's own clock. The start of the solution
        counts as one."""
        self._note, self._noted = _note_calls(root), 0.0
        self.at = self.call[0]
        """When the system told of it the last time."""
        self._told: dict[int, float] = {}
        self._ran: dict[int, float] = {}
        """What each of its threads had waited and run then."""
        self.thread = ''
        """One of them that wanted a CPU then, as /proc names it."""
        self.since: float | None = self.at
        """When it wanted one the last time, if it still does as far as anybody can tell."""
        self._steady = self.at
        """Since when it has wanted one at every look, or at none."""
        _clock.enter(root, self)
        self._tell_others(self.call[1])

    @property
    def rests(self) -> bool:
        """Whether its last call was over when a look met it. A verifier may keep many such, and
        what these wait for a CPU counts for nobody."""
        return self.call[1] < self.at

    def steadily(self) -> float:
        """For how many seconds it has wanted a CPU at every look, or at none."""
        return self.at - self._steady

    def see(self, now: float, solution: _Solution) -> float:
        """Take in what the system tells of the *solution* now. Return what it has waited since the
        last time."""
        # A thread that is new has waited all that is told of it since then.
        waited = solution.share * _longest(self._told, solution.waited)
        # The system adds a wait only once it is over. But if some thread wanted a CPU the last time
        # and one does now, one did all the while, perhaps a third one that no look has met.
        if solution.wants and self.since is not None:
            waited = max(waited, now - self.since)
        waited = max(0.0, min(waited, now - self.at - _more(self._ran, solution.ran)))
        self.wait.add(waited)
        self._told.update(solution.waited)
        self._ran.update(solution.ran)
        if solution.wants != (self.since is not None):
            self._steady = now
        self.since, self.thread, self.at = now if solution.wants else None, solution.thread, now
        return waited

    def _tell_others(self, until: float) -> None:
        """Tell the verifier's other processes *until* when it is in a call, unless they know nearly
        that: many calls take 0.1 ms, and to tell of each would make them 6% longer."""
        if self._note and abs(until - self._noted) > _GLANCE_S:
            self._noted = until
            _ask(lambda: os.utime(self._note, (0, until)))

    def allow(self, seconds: float, step: Callable[[float], bool]) -> float | None:
        """Call *step* with a time to wait until it is done and returns True, then return None. Or
        return the time that the solution had, if that is *seconds* or the run is out of time."""
        _clock.look()
        self.call = time.monotonic(), _GOES_ON
        try:
            return self._allow(seconds, step)
        finally:
            self.call = self.call[0], time.monotonic()
            self._tell_others(self.call[1])

    def _allow(self, seconds: float, step: Callable[[float], bool]) -> float | None:
        (start, _), waited, asked, patient = self.call, 0.0, False, _stretch() > 0
        until = start
        then = self.wait.told()
        self.since = self._steady = start
        while True:
            if (now := time.monotonic()) >= start + _LOOK_S / 4:
                self._tell_others(_GOES_ON)
            # After a last look the judge may wait for a CPU itself until it decides.
            had = (until if asked else now) - start - waited
            left = min(seconds - had, _remaining())
            if left <= 0 and (asked or not patient):
                _clock.over |= had < seconds
                used, limit = self.wait.used - then[1], self.wait.by_limit(then)
                _tell('call', had, waited, used, by_run=had < seconds, by_limit=limit)
                return had
            if patient:
                # When its time is up, a last look may find that it waited, or it ends meanwhile.
                asked, left = left <= 0, max(left, _LOOK_S / 4)
                if asked:
                    _clock.look(at_once=True)
            untold = self._note and self._noted != _GOES_ON
            if step(min(left, max(0.0 if untold else _clock.pause(), _LOOK_S / 4))):
                return None
            until = _clock.look()
            if patient:
                waited = max(waited, self.wait.counted(then))

    def close(self) -> None:
        """End it with its process."""
        _clock.ended(self.root)
        if self._note:
            _ask(lambda: os.unlink(self._note))


def _tell(
    who: str, had: float, waited: float, used: float, *, by_run: bool, by_limit: bool = False
) -> None:
    """Say which limit ended a call, or the run between two calls, on the judge's stderr, which the
    run's result holds. If it *waited* *by_limit*, that of the CPUs of its container is why."""
    ended = 'a call reached its limit'
    if by_run:
        longest = 0 < _stretch() <= _put_off()
        ended = f'the run reached its {"longest time by the clock" if longest else "limit"}'
    said = f'Time limit: {ended}. The {who} had {had:.1f}s'
    if _clock.told:
        said += f' and used {max(0.0, min(had, used)):.1f}s of CPU time'
    if waited >= _LOOK_S:
        first = '' if who == 'call' else 'for its start and '
        why = ", as its container's CPU limit held it back" if by_limit else ''
        said += f'; it waited {waited:.1f}s more {first}for a CPU{why}, which does not count'
    _say(f'{said}.')


def _stretch() -> float:
    """Seconds that the run may last past its deadline, for all that it does not count. With none,
    every limit goes by the clock."""
    return float(_TOLD.get('DEEPGYM_STRETCH', '0'))


def _put_off() -> float:
    """Seconds by which the run's deadline is put off: those that it does not count."""
    return min(_clock.put_off(), _stretch())


def _remaining() -> float:
    """Seconds left before the run's overall deadline."""
    deadline = _TOLD.get('DEEPGYM_DEADLINE')
    if deadline is None:
        return math.inf
    _clock.look()
    return max(0.0, float(deadline) + _put_off() - time.time())


def _so_far() -> float:
    """Seconds since the run began, as the verifier's crash guard noted it, or minus infinity."""
    return time.time() - float(_TOLD.get('DEEPGYM_BEGAN', 'inf'))


def _is_over() -> bool:
    """Whether the run is out of time. If that is found between two calls, say what it had."""
    if not _clock.over and _remaining() <= 0:
        _clock.look(at_once=True)  # which may find that a solution waited
        if _remaining() <= 0:
            _clock.over = True
            if 'DEEPGYM_BEGAN' in _TOLD:  # else nobody knows what it had
                used, limit = _clock.wait.used, _clock.wait.by_limit()
                _tell('run', _so_far() - _put_off(), _put_off(), used, by_run=True, by_limit=limit)
    return _clock.over


def _left_to_start() -> float:
    """Seconds that a solution's process has to report in. While none can work the run is put off,
    for as long as it can be. The first one has as many as that, so that its code has the whole
    limit then, or as many as are left by the clock, if that is more."""
    left = _remaining()
    if left and _clock.idles:
        more = max(0.0, _stretch() - _clock.put_off())
        left = left + more if _clock.reported else max(left - _put_off(), more)
    return min(_LOAD_TIMEOUT_S, left)


def _may_yet_start(end: float) -> bool:
    """Whether a solution's process still has time to report in, until *end* at most. How much is
    not known when it begins: the run may be put off meanwhile."""
    return time.monotonic() < end and (not _is_over() if _consulted else _left_to_start() > 0)


def _notes(kind: str = 'reported') -> tuple[str, str] | None:
    """The folder with the notes of this run, which no solution can reach, and how those of a *kind*
    begin. A process number follows. This *kind* has one for each process of the verifier of which a
    solution has reported in, and 'cut-off' for each in which one was cut off. 'asked' has one for
    each solution (see :func:`_note_calls`). None if there is no such folder."""
    folder, began = _TOLD.get('DEEPGYM_NOTES'), _TOLD.get('DEEPGYM_BEGAN')
    return (folder, f'.{kind}-{began}-') if began and folder else None


def _note_report(kind: str = 'reported') -> None:
    if notes := _notes(kind):
        note = f'{"/".join(notes)}{os.getpid()}'
        # It may be there already, or the disk may be full.
        _ask(lambda: os.close(os.open(note, os.O_CREAT | os.O_EXCL, 0o600)))


def _note_put_off(seconds: float) -> None:
    """Tell the verifier's other processes for how long the run was put off. The size of the note
    says it, in milliseconds. So a new one says 0, and to say more takes no room on the disk."""
    if notes := _notes('put-off'):
        note = f'{"/".join(notes)}{os.getpid()}'
        _ask(lambda: os.close(os.open(note, os.O_CREAT, 0o600)))
        _ask(lambda: os.truncate(note, int(1000 * seconds)))


def _note_calls(root: int) -> str:
    """Begin the note that tells the verifier's other processes until when the solution whose
    process is *root* is in a call. The time of the note says it, by the machine's own clock, and
    its name says who asks. Return its path, or nothing if nobody would read it."""
    notes = _notes('asked') if _stretch() and sys.platform == 'linux' else None
    if notes is None:
        return ''
    note = f'{"/".join(notes)}{os.getpid()}-{_since(os.getpid())}-{root}'
    _ask(lambda: os.close(os.open(note, os.O_CREAT, 0o600)))
    return note


def _notes_of_others(kind: str) -> dict[str, os.stat_result]:
    """What the system tells of the notes of a *kind* by other processes of the verifier, each by
    what its name says after the kind."""
    if not (notes := _notes(kind)):
        return {}
    folder, run = notes
    names = _ask(lambda: os.listdir(folder)) or ()  # The verifier may tidy up there meanwhile.
    those = [name[len(run) :] for name in names if name.startswith(run)]
    others = [name for name in those if name.split('-')[0] != str(os.getpid())]
    told = {name: _ask(functools.partial(os.stat, f'{folder}/{run}{name}')) for name in others}
    return {name: note for name, note in told.items() if note}


def _reported_elsewhere() -> float | None:
    """When the first solution reported in that another process of the verifier has started."""
    return min((note.st_mtime for note in _notes_of_others('reported').values()), default=None)


def _put_off_elsewhere() -> float:
    """For how many seconds the run was put off by the clock of the other process that counted the
    most. The notes say it in milliseconds."""
    return max((note.st_size / 1000 for note in _notes_of_others('put-off').values()), default=0.0)


def _calls_of_others(
    notes: dict[str, os.stat_result], stats: dict[int, list[str]]
) -> dict[int, dict[int, float]]:
    """By each process of the verifier that has left one of these *notes*, until when each of its
    solutions was in a call. *stats* tell of all who were there after the notes were read. So if
    that process is not among them, it has ended, and nobody needs its notes any more."""
    calls = collections.defaultdict(dict)
    for name, note in notes.items():
        judge, since, root = name.split('-')
        if int(judge) not in stats or stats[int(judge)][19] != since:
            _ask(functools.partial(os.unlink, f'{"/".join(_notes("asked"))}{name}'))
        elif int(root) in stats and stats[int(root)][1] == judge:
            calls[int(judge)][int(root)] = note.st_mtime
    return calls


def _judge_waited() -> float:
    """Seconds of the run for which this judge has waited for a CPU, as far as the system tells."""

    def waited() -> float:
        if sys.platform == 'darwin':
            return _macos_process(os.getpid())[1]
        return int(_read('/proc/self/schedstat').split()[1]) / 1e9

    # The system also counts what it waited before the run began.
    return max(0.0, min(_ask(waited) or 0.0, _so_far()))


_Told = TypeVar('_Told')


class _TooManyError(Exception):
    """There is more to look at than a look takes in."""


_GONE = FileNotFoundError, ProcessLookupError
"""What the system says of a process or a thread that has ended. No more is caught around that: a
verifier's own alarm may go off meanwhile, and raise what the verifier waits for."""


def _usage(roots: Iterable[int], beside: Iterable[int]) -> _Usage | None:
    """What the system tells of this judge's solutions, which were started as *roots*, and of the
    others, some of whom were there *beside* them by the last look. None if it does not tell all of
    it, or that is too much."""
    if sys.platform == 'darwin':
        return _ask(lambda: _macos_usage(roots))
    return _ask(lambda: _linux_usage(roots, beside))


def _solutions(roots: dict[int, str]) -> dict[int, _Solution] | None:
    """The solutions that were started as *roots*, each given with a thread that wanted a CPU the
    last time. If all of these still do, that is enough: to find all threads costs ten times as
    much. None if the system does not tell."""
    if sys.platform == 'darwin':  # where a look at the whole machine costs as little
        return _ask(lambda: _macos_usage(roots).solutions)
    if all(roots.values()):
        rank = _rank(os.getpid())
        still = _ask(lambda: {root: _of_thread(thread, rank) for root, thread in roots.items()})
        if still and all(solution.wants for solution in still.values()):
            return still
    return _ask(lambda: _linux_solutions_twice(roots))


def _ask(system: Callable[[], _Told]) -> _Told | None:
    """What *system* tells, or None if it does not."""
    try:
        return system()
    except ImportError:  # a Python without ctypes, say
        return None
    except Exception as exc:
        if _by_a_handler(exc):
            raise
        return None


def _code_of(handler: Callable) -> CodeType | None:
    """What runs as *handler* is called, or None if that is not Python."""
    handler = handler.func if isinstance(handler, functools.partial) else handler
    return getattr(handler, '__code__', None) or getattr(type(handler).__call__, '__code__', None)


def _by_a_handler(exc: BaseException) -> bool:
    """Whether a signal handler of the verifier has raised *exc*, as one for an alarm does. That has
    to come out as it is, at whatever moment.

    It is one of those that are set. One that is no longer set, as it may set another itself, is
    known by an argument: only a handler is given the frame that called it.

    Whoever catches *exc* may not keep its traceback: that holds all who have called it, and so the
    module that one of them has started."""
    handlers = map(signal.getsignal, signal.valid_signals())
    codes = {_code_of(handler) for handler in handlers if callable(handler)}
    where = exc.__traceback__
    while where.tb_next:
        caller, where = where.tb_frame, where.tb_next
        if where.tb_frame.f_code in codes:
            return True
        for given in where.tb_frame.f_locals.values():
            if given is caller or (type(given) is tuple and any(each is caller for each in given)):
                return True
    return False


def _linux_usage(roots: Iterable[int], beside: Iterable[int]) -> _Usage:
    # The judge's control group counts what each program in it used, also one that nobody saw end.
    [line] = [e for e in _read('/proc/self/cgroup').splitlines() if e.startswith('0::')]
    group = f'/sys/fs/cgroup{line[len("0::") :]}'
    solutions, notes = _linux_solutions_twice(roots := {*roots}), _notes_of_others('asked')
    # Who has just ended is not in the list any more, but still has a clock until its parent knows.
    stats = _stats({*map(int, _read(f'{group}/cgroup.procs').split()), *beside})
    calls = _calls_of_others(notes, stats)
    asked = {root: until for told in calls.values() for root, until in told.items()}
    own = dict.fromkeys([int(_TOLD.get('DEEPGYM_FIRST', '0')), os.getpid(), *calls])
    cases = _cases(stats, {**own, **{root: root for root in roots.union(asked)}})
    # In a sandbox with a user for the solutions, one that lost its parent is found by that user.
    user = _isolation().get('uid')
    ended = _used_by_ended_children(stats, cases, user)
    processes = collections.Counter(root for root in cases.values() if root in roots)
    alone = user is None and max(processes.values(), default=0) <= _ALONE
    # All these at one moment, as far as that goes: many programs may work meanwhile.
    ran = _used(ended)
    in_all, at = int(_read(f'{group}/cpu.stat').split()[1]) / 1e6, time.monotonic()
    *working, idle, disk, irq, softirq, stolen = map(int, _read('/proc/stat').split()[1:9])
    machine = (sum(working) + irq + softirq + stolen) / os.sysconf('SC_CLK_TCK')
    ended, throttled = {pid: ended[pid] for pid in ran}, _throttled(group)
    return _Usage(at, in_all, machine, solutions, alone, ran, ended, cases, asked, throttled)


def _throttled(group: str) -> float:
    """What CPU limits have kept from the control group in this folder, in CPU seconds. A limit may
    be that of a group around it, and only that one tells of it then."""
    kept, group = 0, group.rstrip('/')
    while group.startswith('/sys/fs/cgroup'):
        told = _ask(functools.partial(_read, f'{group}/cpu.stat')) or ''
        if found := re.search(r'^throttled_usec (\d+)$', told, re.MULTILINE):
            kept += int(found[1])
        group = os.path.dirname(group)
    return kept / 1e6


def _linux_solutions_twice(roots: Iterable[int]) -> dict[int, _Solution]:
    """What :func:`_linux_solutions` tells, read again if no solution seems to want a CPU: one
    thread may have woken another, and each was read while it slept."""
    solutions = _linux_solutions(roots)
    if any(solution.wants for solution in solutions.values()):
        return solutions
    return _linux_solutions(roots)


def _linux_solutions(roots: Iterable[int]) -> dict[int, _Solution]:
    """The solutions that were started as *roots*."""
    judge = os.getpid()
    rank, session = _rank(judge), _session(judge)
    told = {root: [] for root in roots}
    for pid, root, threads in _started(judge, told):
        if root is None or _session(pid) != session:
            continue
        for thread in threads:
            with contextlib.suppress(*_GONE):
                told[root].append(_of_thread(f'{pid}/task/{thread}', rank))
    return {root: _together(threads) for root, threads in told.items()}


def _of_thread(thread: str, rank: tuple) -> _Solution:
    """What the system tells of a solution by one *thread* of it, as /proc names it. If that gave
    itself a lower rank than *rank*, the judge's, its waits are its own doing."""
    number = int(thread.rpartition('/')[2])
    ran, waited, _ = (int(count) / 1e9 for count in _read(f'/proc/{thread}/schedstat').split())
    if _rank(number) != rank:
        return _Solution({}, False, 1.0, {number: ran})
    wants = _stat(thread)[0] == 'R'
    return _Solution({number: waited}, wants, 1.0, {number: ran}, thread * wants)


def _together(threads: list[_Solution]) -> _Solution:
    """What the system tells of a solution, given that of each of its *threads*."""
    wanting = next((told.thread for told in threads if told.wants), '')
    waited = {number: seconds for told in threads for number, seconds in told.waited.items()}
    ran = {number: seconds for told in threads for number, seconds in told.ran.items()}
    return _Solution(waited, bool(wanting), 1.0, ran, wanting)


def _started(judge: int, roots: Collection[int]) -> Iterator[tuple[int, int | None, list[str]]]:
    """The *judge* and every process that it or one of these has started, but for the solutions that
    rest: its number, the one of *roots* that it is or comes from, and its threads.

    Raises:
        _TooManyError: If they have more than :data:`_MOST_THREADS` in all.
    """
    found: list[tuple[int, int | None]] = [(judge, None)]
    number = 0
    for pid, root in found:
        threads = []
        with contextlib.suppress(*_GONE):
            threads = os.listdir(f'/proc/{pid}/task')
        number += len(threads)
        if number > _MOST_THREADS:
            raise _TooManyError
        for thread in threads:
            with contextlib.suppress(*_GONE):
                for child in _children(pid, thread):
                    if not ((meter := _clock.meters.get(child)) and meter.rests):
                        found.append((child, child if child in roots else root))
        yield pid, root, threads


def _used(processes: Iterable[int]) -> dict[int, float]:
    """The CPU seconds of each of *processes* that has not ended."""
    used = {}
    for pid in processes:
        try:
            used[pid] = time.clock_gettime(~pid << 3 | 2)  # as clock_getcpuclockid(3) names it
        except OSError as exc:
            if exc.errno != errno.EINVAL:  # what the system says of one that has ended
                raise
    return used


def _stats(processes: Collection[int]) -> dict[int, list[str]]:
    """What :func:`_stat` tells of each of *processes* that has not ended.

    Raises:
        _TooManyError: If they are more than :data:`_MOST_PROCESSES`.
    """
    if len(processes) > _MOST_PROCESSES:
        raise _TooManyError
    stats = {}
    for pid in processes:
        with contextlib.suppress(*_GONE):
            stats[pid] = _stat(str(pid))
    return stats


def _used_by_ended_children(
    stats: dict[int, list[str]], cases: dict[int, int | None], user: int | None
) -> dict[int, float]:
    """For each process that *stats* tell of, the CPU seconds of its children that have ended, which
    nobody else tells of any more. If the solutions have a *user*, those of its processes that are
    not in *cases* are left out, and no child of the other programs counts: a solution may have left
    it behind."""
    used, tick = {}, os.sysconf('SC_CLK_TCK')
    for pid, stat in stats.items():
        with contextlib.suppress(*_GONE):
            if user is None or pid in cases:
                used[pid] = sum(map(int, stat[13:15])) / tick
            elif f'\nUid:\t{user}\t' not in _read(f'/proc/{pid}/status'):
                used[pid] = 0.0
    return used


def _cases(stats: dict[int, list[str]], known: dict[int, int | None]) -> dict[int, int | None]:
    """The processes of the run among those that *stats* tell of (see :attr:`_Usage.cases`): those
    that are *known*, and what these have started. But what one of the verifier's own has started in
    another session may be a solution of which nobody has told."""
    children = collections.defaultdict(list)
    for pid, stat in stats.items():
        children[int(stat[1])].append(pid)
    cases = {pid: root for pid, root in known.items() if pid in stats}
    for pid in (found := [*cases]):
        for child in children[pid]:
            known_too = cases[pid] is not None or stats[child][3] == stats[pid][3]
            if known_too and child not in cases:
                cases[child] = cases[pid]
                found.append(child)
    return cases


def _read(path: str) -> str:
    with open(path, encoding='utf-8', errors='replace') as handle:
        return handle.read()


def _children(process: int, thread: str = '') -> list[int]:
    """The processes that *thread* of *process* has started. Without a *thread*, those that its
    first thread has started."""
    return [*map(int, _read(f'/proc/{process}/task/{thread or process}/children').split())]


def _stat(process: str) -> list[str]:
    """The ``stat`` file of *process* in /proc, from its third field on, the state."""
    return _read(f'/proc/{process}/stat').rpartition(')')[2].split()


def _rank(thread: int) -> tuple:
    """What decides how soon *thread* gets a CPU: its nice value, its policy and which CPUs it may
    use."""
    nice = os.getpriority(os.PRIO_PROCESS, thread)
    return nice, os.sched_getscheduler(thread), os.sched_getaffinity(thread)


def _session(pid: int) -> str:
    """The nice value of the session of *pid*, which some kernels share a CPU by."""
    with contextlib.suppress(*_GONE):
        return _read(f'/proc/{pid}/autogroup').rpartition(' ')[2]
    return ''


@_cache
def _macos() -> tuple[Any, int, float]:
    """The system's library, the number by which it knows this machine, and the seconds of one of
    the units that it counts CPU time in."""
    import ctypes

    library, usage = ctypes.CDLL(None), (ctypes.c_uint64 * 64)()
    library.proc_pid_rusage(os.getpid(), 4, usage)
    # By this process, as mach_timebase_info says another unit to a Python made for Intel.
    return library, library.mach_host_self(), time.process_time() / (usage[2] + usage[3])


def _macos_process(pid: int) -> tuple[float, float]:
    """The seconds of CPU time that the threads of process *pid* have used, and those that they have
    waited for a CPU.

    Raises:
        ProcessLookupError: If it has ended.
    """
    import ctypes

    library, _, unit = _macos()
    usage = (ctypes.c_uint64 * 64)()  # rusage_info_v4 of <sys/resource.h>
    if library.proc_pid_rusage(pid, 4, usage):
        raise ProcessLookupError(pid)
    ran = (usage[2] + usage[3]) * unit
    return ran, usage[36] * unit - ran


def _macos_usage(roots: Iterable[int]) -> _Usage:
    """On macOS a solution is always one process, of whose threads the system tells the sum."""
    import ctypes
    import resource

    library, machine, unit = _macos()
    reaped, ran, solutions = resource.getrusage(resource.RUSAGE_CHILDREN), {}, {}
    for root in roots:
        task = (ctypes.c_int32 * 24)()  # proc_taskinfo of <sys/proc_info.h>
        try:
            used, waited = _macos_process(root)
        except ProcessLookupError:
            continue
        if not library.proc_pidinfo(root, 4, ctypes.c_uint64(0), task, ctypes.sizeof(task)):
            continue  # it has ended
        ready = task[22]
        lowered = os.getpriority(os.PRIO_PROCESS, root) != os.nice(0)
        ran[root] = used
        # So the wait is shared out among those that want a CPU now.
        share = 0.0 if lowered else 1 / max(1, ready)
        solutions[root] = _Solution({root: waited}, ready > 0 and not lowered, share, {root: used})
    # host_cpu_load_info of <mach/host_info.h>
    load = (ctypes.c_uint32 * 4)()
    size = ctypes.c_uint32(len(load))
    if library.host_statistics(machine, 3, load, ctypes.byref(size)):
        raise OSError('host_statistics failed')
    user, system, _, nice = load
    busy = (user + system + nice) / os.sysconf('SC_CLK_TCK')
    cases, judge = {root: root for root in ran}, os.getpid()
    ended = {**dict.fromkeys(ran, 0.0), judge: reaped.ru_utime + reaped.ru_stime}
    ran[judge], cases[judge] = time.process_time(), None
    group = sum(ran.values()) + ended[judge]
    return _Usage(time.monotonic(), group, busy, solutions, True, ran, ended, cases)


_case_limit: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    'deepgym_case_limit', default=None
)


@contextlib.contextmanager
def case_timeout(seconds: float) -> Iterator[None]:
    """Give each solution call made in the block *seconds* instead of DEEPGYM_CASE_TIMEOUT.

    For a case known to be slow on a correct answer. The run's deadline still caps it.
    """
    token = _case_limit.set(seconds)
    try:
        yield
    finally:
        _case_limit.reset(token)


def _call_timeout() -> float:
    """Seconds one call may take. The run's deadline may end it before. A verifier may put a number
    of its own into DEEPGYM_CASE_TIMEOUT."""
    limit = _case_limit.get()
    if limit is not None:
        return limit
    with contextlib.suppress(KeyError, ValueError):
        return float(os.environ['DEEPGYM_CASE_TIMEOUT'])
    return float(_TOLD.get('DEEPGYM_CASE_TIMEOUT', '10'))


def _spent() -> bool:
    """Whether the solution used up the run: its own code, or the verifier on its text, with a
    diff that takes too long to apply, say. That is its timeout, and not a failure to start it."""
    return (_source_read or _consulted) and _is_over()


def _session_workspace() -> str | None:
    """A session verifier works inside the agent's directory; a single-turn judge does not, and
    neither does one whose working folder was removed."""
    workspace = _TOLD.get('DEEPGYM_POLICY_DIR', '').partition(os.pathsep)[0]
    if workspace and (here := _ask(os.getcwd)):
        root = os.path.realpath(workspace)
        if os.path.commonpath((here, root)) == root:
            return workspace
    return None


def file_witness_id(name: str, source: bytes) -> str:
    """Identify the submitted bytes at a particular relative path."""
    with _first_lock:
        import hashlib

    digest = hashlib.sha256(name.encode('utf-8') + b'\0')
    digest.update(source)
    return digest.hexdigest()


def _watched() -> bool:
    """Whether QA has asked which files of the solution run. An ordinary run watches nothing."""
    return _TOLD.get('DEEPGYM_WITNESS', '0') != '0'


def _witness_id(path: str) -> str | None:
    """In a QA run, identify the file at *path* the way QA knows a plain answer.

    That is its bytes under the name ``solution.py``, wherever the verifier put it, read
    before the file runs. QA asks with DEEPGYM_WITNESS=1: an ordinary run reads nothing here
    and gets None. Nothing watches inside the process of an answer that runs directly, so
    the judge's side reports this identity as a ``call`` once it has seen the file run: a
    script that started, or a loaded module that answered a call or a read.
    """
    if _TOLD.get('DEEPGYM_WITNESS') != '1':
        return None

    def look() -> str:
        with open(path, 'rb') as handle:
            return file_witness_id('solution.py', handle.read())

    return _ask(look)


_TOOL = 5
"""The number by which :class:`_FileCalls` asks ``sys.monitoring``. Python means it for optimizers:
debuggers, profilers and coverage tools have others, and whoever takes any takes 3 or 4."""


def _inner(code: CodeType) -> list[CodeType]:
    """The functions, classes and comprehensions right in *code*."""
    return [part for part in code.co_consts if isinstance(part, CodeType)]


class _FileCalls:
    """Bind calls to the bytes the isolated Python process actually compiled."""

    def __init__(self, root: str, main_script: str | None = None) -> None:
        from importlib.machinery import SourceFileLoader

        self._code: dict[int, tuple[CodeType, str]] = {}
        self._files: set[str] = set()
        """Those with something in them to call."""
        self._look: Callable[[], None] | None = None
        """What :meth:`_hooked` does about a new one."""
        self._anew = True
        """Whether :meth:`_monitored` has to look again at each function that it was shown."""
        roots = (root, os.path.realpath(root))
        original = SourceFileLoader.get_code

        def get_code(loader: SourceFileLoader, fullname: str) -> CodeType:
            path = os.path.abspath(loader.path)
            name = next(
                (os.path.relpath(path, base) for base in roots if path.startswith(base + os.sep)),
                None,
            )
            if name is None and path != main_script:
                return original(loader, fullname)
            source = loader.get_data(path)
            code = loader.source_to_code(source, path)
            if name is None:
                return code
            identity = file_witness_id(name, source)
            # Only the main script counts as called when its file runs.
            pending = [code] if path == main_script else _inner(code)
            while pending:
                obj = pending.pop()
                # Distinct sources can compile to equal code. Keep the object alive for its ID.
                self._code[id(obj)] = (obj, identity)
                self._files.add(identity)
                pending.extend(_inner(obj))
            if self._look:
                self._look()
            return code

        # This process only serves one solution. Lazy imports must use the same loader as entry.
        SourceFileLoader.get_code = get_code

    def observe(
        self, until: Collection[str] = (), known: Collection[str] = ()
    ) -> contextlib.AbstractContextManager[set[str]]:
        """Give a set that gets each file of which a function is called meanwhile.

        From Python 3.12 on that costs next to nothing. Before, it only sees this thread, and each
        call takes longer until every one of *until* (without any, every file that is loaded) is in
        the set or in *known*. A solution that needs for itself what this looks with gets it, and
        each of its files that is loaded then counts as called.
        """
        monitoring = getattr(sys, 'monitoring', None)
        if monitoring and monitoring.get_tool(_TOOL) is None:
            return self._monitored()
        return self._hooked(until, known)

    @contextlib.contextmanager
    def _monitored(self) -> Iterator[set[str]]:
        """Look at the first call of each function."""
        seen: set[str] = set()
        monitoring, use_tool_id = sys.monitoring, sys.monitoring.use_tool_id
        on = monitoring.events
        events = on.PY_START, on.PY_RESUME, on.PY_THROW

        def look(code: CodeType, offset: int, *thrown: BaseException) -> Any:
            if record := self._code.get(id(code)):
                seen.add(record[1])
            return None if thrown else monitoring.DISABLE  # Python refuses that for PY_THROW.

        def end() -> None:
            monitoring.use_tool_id = use_tool_id
            if monitoring.get_tool(_TOOL) == 'deepgym':
                monitoring.set_events(_TOOL, 0)
                monitoring.free_tool_id(_TOOL)
            else:  # The solution has taken it, and may have freed it since.
                seen.update(self._files)

        def give_way(number: int, name: str) -> None:
            if number == _TOOL:
                end()
                monitoring.restart_events()  # It is shown what was shown here, too.
            use_tool_id(number, name)

        use_tool_id(_TOOL, 'deepgym')
        for event in events:
            monitoring.register_callback(_TOOL, event, look)
        if self._anew:  # What a call that raised has shown is lost, say.
            monitoring.restart_events()
        self._anew = True
        monitoring.set_events(_TOOL, sum(events))
        monitoring.use_tool_id = give_way
        try:
            yield seen
            self._anew = False
        finally:
            end()

    @contextlib.contextmanager
    def _hooked(self, until: Collection[str], known: Collection[str]) -> Iterator[set[str]]:
        """Look at every call of this thread, as long as one may show another file."""
        seen: set[str] = set()
        thread, looks = threading.get_ident(), False

        def calls(frame: FrameType, event: str, arg: Any) -> None:
            record = self._code.get(id(frame.f_code)) if event == 'call' else None
            if record and record[1] not in seen:
                seen.add(record[1])
                look()

        def look() -> None:
            nonlocal looks
            here = threading.get_ident() == thread
            if here and sys.getprofile() in (None, calls):
                looks = not set(until or self._files).issubset(seen.union(known))
                sys.setprofile(calls if looks else None)
            elif here or not looks:
                # The solution profiles itself, or this thread would call unseen what another loads.
                seen.update(self._files)

        self._look = look
        look()
        try:
            yield seen
        finally:
            self._look = None
            if sys.getprofile() is calls:
                sys.setprofile(None)
            elif looks:  # The solution has profiled itself.
                seen.update(self._files)


def _witness_script(root: str, mark: str, argv: list[str]) -> None:
    """Run the ordinary script entry, and with a *mark* report only tracked source code that
    executed."""
    import runpy
    from importlib.machinery import SourceFileLoader
    from types import ModuleType

    path = argv[0]
    if not os.path.exists(path):
        # Preserve Python's normal missing-script diagnostic and exit code.
        os.execv(sys.executable, [sys.executable, '-B', *argv])
    calls = _FileCalls(root, main_script=path)
    sys.argv = argv
    sys.path[0] = os.path.dirname(path)
    seen: Collection[str] = ()
    try:
        with calls.observe() if mark else contextlib.nullcontext(()) as seen:
            if path.endswith('.py'):
                loader = SourceFileLoader('__main__', path)
                main = ModuleType('__main__')
                main.__file__, main.__loader__, main.__cached__ = path, loader, None
                sys.modules['__main__'] = main
                # The regular Python script entry reads source directly, ignoring cached bytecode.
                loader.exec_module(main)
            else:
                runpy.run_path(path, run_name='__main__')
    finally:
        for identity in sorted(seen):
            os.write(2, f'\n{mark} {identity}\n'.encode())


def run_solution(
    solution_path: str,
    args: Sequence[str] = (),
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    input: str | None = None,
    timeout: float | None = None,
    allow_subprocess: bool = False,
    loopback_port: int | None = None,
) -> subprocess.CompletedProcess:
    """Run the solution as a script in the isolated domain.

    *cwd* (default: a fresh scratch directory) is the only place it may write;
    pass any output location inside it and read results back with
    :func:`read_output`. *env* adds variables to an otherwise empty environment.
    Anything the script leaves running is killed when it exits. On macOS the script
    can't start subprocesses, and *allow_subprocess* is refused: no local sandbox there
    contains a child that detaches, which could outlive the script and change what the
    judge reads next. *loopback_port* lets it connect to a server the judge runs on
    127.0.0.1 at that port; the rest of the network stays unreachable.

    Raises:
        subprocess.TimeoutExpired: If it runs past *timeout* (default: the case timeout),
            or the run was out of time before it started and the verifier had read the
            solution's text (see :func:`solution_source`); a :class:`SolutionError` too.
        LaunchError: If the process can't be started, or never got Python going, before
            any solution code has run; after that, a :class:`SolutionError`. Whatever has
            run, also for *allow_subprocess* in the macOS sandbox, and for a machine that has
            no namespace left (:class:`NoNamespaceError`).
    """
    options = (cwd, env, input, timeout, allow_subprocess, loopback_port)
    once = functools.partial(_run_solution, solution_path, args, *options)
    return _unless_cut_off(lambda: _until_it_starts(once))


def _run_solution(
    solution_path: str,
    args: Sequence[str],
    cwd: str | None,
    env: dict[str, str] | None,
    input: str | None,
    timeout: float | None,
    allow_subprocess: bool,
    loopback_port: int | None,
) -> subprocess.CompletedProcess:
    """Try :func:`run_solution` once."""
    global _consulted
    if allow_subprocess and _isolation()['kind'] == 'macos':
        raise LaunchError(
            'allow_subprocess needs a sandbox that contains every process the solution '
            'starts, which sandbox-exec cannot: run this environment on Linux (bwrap) or '
            'in a sandbox provider (docker, apple, daytona, modal, e2b)'
        )
    path = os.path.abspath(solution_path)
    nonce = _TOLD.get('DEEPGYM_CONSULTED')
    root = _session_workspace()
    if root is None and cwd and (_applied_files or _TOLD.get('DEEPGYM_PATCH_DRIVER') == '1'):
        policy = _TOLD.get('DEEPGYM_POLICY_DIR', '')
        # The standard answer is executed directly. A patch driver runs from its staged tree.
        if path not in {os.path.join(p, 'solution.py') for p in (policy, os.path.realpath(policy))}:
            root = os.path.abspath(cwd)
    command = [_python(), '-B', path, *args]
    script = command
    mark = ''
    if nonce and root:
        mark = os.urandom(16).hex() if _watched() else ''
        script = [
            _python(),
            '-B',
            _runtime(),
            '--witness-script',
            root,
            mark,
            path,
            *args,
        ]
    limit = _call_timeout() if timeout is None else timeout
    if _spent():
        raise _marked(subprocess.TimeoutExpired, SolutionTimeoutError)(command, 0.0)
    witness = _witness_id(path) if nonce else None
    data = None if input is None else input.encode()
    _clock.starts()
    with contextlib.ExitStack() as stack:
        with _launching():
            _fill_standard_files()
            _preflight()
            _start_watcher()
            workdir = os.path.abspath(cwd or _scratch_dir())
            # Output goes to files, not pipes: a forked child holding a pipe open would
            # keep us waiting (and alive to tamper) after the script itself exits.
            out = stack.enter_context(_output_file())
            err = stack.enter_context(_output_file())
            forwarder = stack.enter_context(_loopback(loopback_port))
            prefix, signal_fds, up, release = stack.enter_context(_start_signal())
            launch = [*prefix, *forwarder, *script]
            argv = _launch_argv(launch, workdir, env, allow_subprocess, loopback_port, bool(_guard))
            with _start_lock:
                proc = _popen(
                    argv,
                    stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                    stdout=out,
                    stderr=err,
                    cwd=workdir,
                    env=_launchers_env(),
                    start_new_session=True,
                    pass_fds=signal_fds,
                )
                rest = None if data is None else _give_input(proc.stdin, data)
            meter = _Meter(proc.pid)
            with _held(proc, meter):
                _watch_group(proc.pid)
                if rest:
                    _thread.start_new_thread(_feed, (proc.stdin, rest))
            del data, rest  # They may be large, and the script may run for long.
        with _held(proc, meter):
            _await_start(proc, up, meter, err)
            with _launching():
                # The mark goes out first: a solution that dies or hangs the moment it is
                # released must not beat it and pass for one that never started.
                _announce()
                release()
        _consulted = True
        try:
            with _end_of(proc) as ended:
                had = meter.allow(limit, ended)
        finally:
            try:
                with _launching():
                    _kill(proc)
                # Not in _launching, which would take a verifier's own alarm for a failed start.
                _wait_for_the_rest(meter.process_1)
            finally:
                meter.close()  # only now can nothing of it be at work
        if witness:  # the file ran as a script, however it ended
            _say(f'\n{nonce} {witness} call')
        if had is not None:
            raise _marked(subprocess.TimeoutExpired, SolutionTimeoutError)(argv, min(had, limit))
        out.seek(0)
        err.seek(0)
        stdout, stderr = _captured(out, 'stdout'), _captured(err, 'stderr')
    if mark:
        pattern = rf'\n{mark} ([a-f0-9]{{64}})\n'
        for identity in re.findall(pattern, stderr):
            _say(f'\n{nonce} {identity} exit {proc.returncode}')
        stderr = re.sub(pattern, '', stderr)
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


@contextlib.contextmanager
def _end_of(proc: subprocess.Popen) -> Iterator[Callable[[float], bool]]:
    """Yield a function that waits some seconds for the end of *proc* and says whether it has ended.

    Linux wakes the judge at that moment. ``Popen.wait`` looks for it, after pauses that get longer
    each time, so it learns of it late, and a busy machine has no CPU to spare for the looks.
    """
    with _pidfd(proc.pid) as fd:
        wait_for_it: Callable[[float], object] = proc.wait
        if fd is not None:
            wait_for_it = functools.partial(_has_ended, fd)

        def ended(wait: float) -> bool:
            with contextlib.suppress(subprocess.TimeoutExpired):
                wait_for_it(wait)
            return proc.poll() is not None

        yield ended


@contextlib.contextmanager
def _held(proc: subprocess.Popen, meter: _Meter) -> Iterator[None]:
    """End *proc* if something fails before it is released. No solution code has run then."""
    try:
        yield
    except BaseException:
        meter.close()
        _kill(proc)
        raise


def _await_start(
    proc: subprocess.Popen, up: Callable[..., bool], meter: _Meter, err: IO[bytes]
) -> None:
    """Wait until *proc*, a script's process, is up: its limits start after that. Until then *err*
    has the launcher's words.

    Nothing is caught around this, as a verifier's own alarm may go off meanwhile.

    Raises:
        LaunchError: If the first one is not up in time.
        SolutionError: If a later one is not. That is a timeout if the run is over.
    """
    end = time.monotonic() + _LOAD_TIMEOUT_S
    while not up(_LOOK_S):
        if proc.poll() is not None or not _may_yet_start(end):
            if _consulted and _is_over():  # earlier ones used up the run
                raise _marked(subprocess.TimeoutExpired, SolutionTimeoutError)(proc.args, 0.0)
            err.seek(0)
            raise _launch_failure('the solution process did not start', err.read(2000))
    _clock.started(meter)


def _give_input(pipe: IO[bytes], data: bytes) -> memoryview:
    """Write to *pipe*, which is new, as much of a script's input as it holds. If that is all, close
    it. Return the rest, for :func:`_feed`.

    :data:`_start_lock` is held. A process that is forked while the pipe is open has it too, and the
    script would wait for the end of its input until that process gets to :func:`_leave_inputs`,
    which takes long without a free CPU. How much a pipe holds is known to the system alone, so it
    is asked by a write that does not wait.
    """
    _open_by_path(pipe)
    fd = pipe.fileno()
    os.set_blocking(fd, False)
    rest = memoryview(data)[_ask(lambda: os.write(fd, data)) or 0 :]
    if rest:  # It is full, or the launcher has ended.
        os.set_blocking(fd, True)
        _inputs.add(pipe)
    else:
        pipe.close()
    return rest


def _feed(pipe: IO[bytes], data: memoryview) -> None:
    """Write the rest of a script's input, however late it reads it, or until it ends."""
    with contextlib.suppress(OSError):
        pipe.write(data)
        pipe.flush()
    with _first_lock, contextlib.suppress(OSError):
        _inputs.discard(pipe)
        pipe.close()


def _captured(stream: Any, name: str) -> str:
    """What a script printed to *name*, whole.

    Raises:
        SolutionError: If it printed more than :data:`_MAX_MESSAGE` bytes there.
    """
    data = stream.read(_MAX_MESSAGE + 1)
    if len(data) > _MAX_MESSAGE:
        raise SolutionError(f'the solution printed more than {_MAX_MESSAGE} bytes to {name}')
    return data.decode('utf-8', 'replace')


def _open_inside(path: str, root: str) -> int:
    """Open *path* for reading, walking from *root* one component at a time.

    No component may be a symlink, so a solution can't redirect the judge to its
    own files, even by swapping a directory between a check and the open.
    """
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    parts = rel.split(os.sep)
    if rel in ('.', '') or parts[0] == '..' or os.path.isabs(rel):
        raise PermissionError(f'{path} is not inside {root}')
    fd = os.open(os.path.realpath(root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
    finally:
        os.close(fd)


def read_output(path: str, root: str) -> str:
    """Read a text file the solution produced, refusing symlinks and paths outside *root*.

    A solution could otherwise point its "output" at a judge file and have the
    judge read, say, expected answers back as if it had produced them.

    Raises:
        OSError: If the file is missing, reached through a symlink, or outside *root*.
    """
    with os.fdopen(_open_inside(path, root), encoding='utf-8') as handle:
        return handle.read()


def read_output_bytes(path: str, root: str, limit: int = _MAX_MESSAGE) -> bytes:
    """Binary twin of :func:`read_output`, for a file of at most *limit* bytes.

    Raises:
        OSError: As :func:`read_output`, or (EFBIG) if the file holds more than *limit*
            bytes: never just a prefix of it.
    """
    with os.fdopen(_open_inside(path, root), 'rb') as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise OSError(errno.EFBIG, f'{path} holds more than {limit} bytes')
    return data


def solution_source(solution_path: str, name: str | None = None) -> str:
    """Return the solution's source text, or one top-level def/class by *name*.

    Reads the file without running it, for static checks such as hardcoding.
    If *name* isn't a top-level def or class (a lambda, an alias, a conditional
    def), the whole file is returned so the check still sees the code.

    The run's time is the solution's from this read on. A verifier that then uses it up
    before the solution starts (on a diff that takes too long to apply, say) gets a
    :class:`SolutionTimeoutError` from the call that would start it, not a
    :class:`LaunchError`.
    """
    global _source_read
    with open(solution_path, encoding='utf-8') as handle:
        source = handle.read()
    _source_read = _source_read or _remaining() > 0
    if name is None:
        return source
    with _first_lock:
        import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for node in tree.body:
        if isinstance(node, defs) and node.name == name:
            return ast.get_source_segment(source, node) or source
    return source


_HUNK_HEADER = re.compile(r'@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@')
# How a hunk's lines start. A blank one is blank context whose leading space was stripped.
_HUNK_TAGS = frozenset(('', ' ', '+', '-', '\\'))
# Also a header without numbers, but not Ruby's @@name.
_HUNK_START = re.compile(r'@@(?: |\Z)')
# Where a diff goes on behind a hunk, or the fence around the diff ends.
_HUNK_OVER = re.compile(rf'{_HUNK_START.pattern}|diff |Index: |```|~~~')
# A changed line. Text behind a diff can look like one: a list's item, a rule, a mail's end.
_CHANGED = re.compile(r'(?![-+] \S|--+ ?\Z)[-+]')
# A heading like "--- in short ---". The removed line of a table can look the same.
_HEADING = re.compile(r'(--+)[^-].*[^-]\1\Z')
# Git's extended headers for the file operations apply_patch refuses.
_FILE_OPS = re.compile(r'(?:new|deleted) file mode |(?:rename|copy) (?:from|to) ')
# str.splitlines also breaks at U+2028 and other separators a string literal may contain.
_LINE = re.compile(r'.*\n|.+\Z')


def _without(text: str, end: str) -> str:
    """``str.removesuffix``, which Python has since 3.9."""
    return text[: -len(end)] if text.endswith(end) else text


def _diff_path(header: str) -> str:
    """File name from a ``--- a/x`` or ``+++ b/x`` line, without the a/ or b/ prefix.

    Git quotes a path with special characters C-style (``"b/caf\\303\\251.py"``), or with
    the characters left as they are under ``core.quotePath=false``; that is decoded first.
    """
    path = header[4:].split('\t')[0].strip()
    if len(path) > 1 and path[0] == path[-1] == '"':
        # Literal characters go in as UTF-8 bytes, which unicode_escape maps one to one
        # onto Latin-1 characters, exactly as it maps the octal escapes.
        escaped = path[1:-1].encode('utf-8').decode('unicode_escape')
        path = escaped.encode('latin-1').decode('utf-8')
    return path[2:] if path.startswith(('a/', 'b/')) else path


def _first_mismatch(source: list[str], old: list[str], at: int) -> int | None:
    """Return the index of the first line where *source* differs from *old* at *at*, or None."""
    for index, body in enumerate(old, at):
        if index >= len(source) or source[index].rstrip('\r\n') != body:
            return index
    return None


_HALF = 0x88000
"""Half of the code points a string can hold: a line's sign takes one from each half."""


class _Lines:
    """A file's lines while a patch is applied to it, and where a hunk's lines are in them.

    Trying a hunk at one line after another costs the file's lines, in Python steps, for
    every hunk that is not where its header says. So the file is also kept as one string of
    signs: two characters per line, the same two for every line with the same text. A hunk
    is then a run of signs that ``str.find`` looks for. The first character of a sign is
    from the lower half of the code points and the second from the upper half, so a run is
    only found where a line starts. That gives 3 * 10**11 different signs.

    The signs, and how many lines hold each text, are made by the first search and kept in
    step by :meth:`replace`. A patch of many blocks for one file does not read the file
    again for each block: a block costs a copy of the list of lines and of the signs.

    What is left: a hunk with no line of its own (the file holds each of its lines more
    than once), under a header far from where it fits, is found by a search of the lines
    in between, a few nanoseconds a line. 20,000 such hunks on 100,000 lines take seconds.
    A list of line numbers for each text, kept in step with the file, would make that
    search a lookup.
    """

    def __init__(self, text: str) -> None:
        self.lines: list[str] = _LINE.findall(text)
        self._signs: dict[str, str] = {}
        # Both stand for self.lines while _index is a string, and for nothing while it is None.
        self._copies: collections.Counter[str] = collections.Counter()
        self._index: str | None = None

    def _sign(self, body: str) -> str:
        """Return the two characters that stand for a line with the text *body*."""
        sign = self._signs.get(body)
        if sign is None:
            number = len(self._signs)
            sign = self._signs[body] = chr(number % _HALF) + chr(_HALF + number // _HALF)
        return sign

    def place(
        self, old: list[str], stated: int, floor: int, offset: int, *, alone: bool = False
    ) -> int | None:
        """Return the index of the line where a hunk's *old* lines all match, or None if nowhere.

        That is *stated*, the line the hunk's header names, when they match there. Otherwise
        it is the nearest line at or after *floor* (where the hunk before ends) where they
        do, counted from *stated* plus *offset* (how far the hunk before sat from its own
        header), the later line first at equal distance, as ``patch`` searches. With *alone*
        it is None if there are several such lines.
        """
        if _first_mismatch(self.lines, old, stated) is None:
            return stated
        last = len(self.lines) - len(old)
        if last < floor:
            return None
        if self._index is None:
            bodies = [line.rstrip('\r\n') for line in self.lines]
            self._copies = collections.Counter(bodies)
            self._index = ''.join(map(self._sign, bodies))
        copies = min(self._copies[body] for body in old)
        if not copies:
            return None
        sought = ''.join(self._signs[body] for body in old)
        if copies == 1:
            # A line the file holds once leaves the hunk one place at most. Looking for it
            # from the hunk before passes each line once for all the hunks of a block.
            at = self._index.find(sought, 2 * floor)
            return at // 2 if at >= 0 else None
        if alone and self._index.find(sought, 2 * floor) != self._index.rfind(sought, 2 * floor):
            return None
        # A header can name any line. Starting from the nearest line the hunk can take gives
        # the same order as starting from a line outside them, without counting up to it.
        center = 2 * min(max(stated + offset, floor), last)
        behind = self._index.rfind(sought, 2 * floor, center + len(sought) - 2)
        if behind < 0:
            ahead = self._index.find(sought, center)
            return ahead // 2 if ahead >= 0 else None
        # A place ahead counts only when it is no further from the center than this one.
        ahead = self._index.find(sought, center, 2 * center - behind + len(sought))
        return (ahead if ahead >= 0 else behind) // 2

    def replace(self, edits: Sequence[tuple[int, int, list[str]]]) -> None:
        """Put each edit's new lines in place of the lines it covers.

        Args:
            edits: ``(start, count, new)`` for *count* lines from index *start*, in the
                order of the lines and not overlapping.
        """
        lines, index = self.lines, self._index
        # One new list for all the edits: changing the old one in place would move the
        # lines after each edit, which costs more once a block has many hunks.
        self.lines, signs, seams, pos = [], [], [], 0
        for start, count, new in edits:
            self.lines += lines[pos:start]
            # The line before the new ones, and each of them, may now have a line after it.
            seams += range(max(len(self.lines) - 1, 0), len(self.lines) + len(new))
            self.lines += new
            if index is not None:
                bodies = [line.rstrip('\r\n') for line in new]
                self._copies.subtract(line.rstrip('\r\n') for line in lines[start : start + count])
                self._copies.update(bodies)
                signs += [index[2 * pos : 2 * start], *map(self._sign, bodies)]
            pos = start + count
        self.lines += lines[pos:]
        final = len(self.lines) - 1
        if any(at < final and not self.lines[at].endswith('\n') for at in seams):
            # A line left without its newline is one line with the next, as in the file.
            self.lines, self._index = _LINE.findall(''.join(self.lines)), None
        elif index is not None:
            self._index = ''.join([*signs, index[2 * pos :]])


class _Applied(NamedTuple):
    """A hunk that was applied: its lines in the patch are those from *body* to *stop*. It took
    *removed* lines of the file from the index *start* on, and put *added* lines there.
    *miscounted* says how its header counts them wrong, or nothing."""

    body: int
    stop: int
    start: int
    removed: int
    added: int
    miscounted: str


def _names_file(lines: list[str], index: int) -> bool:
    """Whether the ``---`` and ``+++`` lines of a file are at *index*."""
    following = ''.join(lines[index + 1 : index + 2])
    return lines[index].startswith('--- ') and following.startswith('+++ ')


def _starts_file(lines: list[str], index: int) -> bool:
    """Whether a file's header is at *index*, or one half of it and then a hunk."""
    half = lines[index].startswith(('--- ', '+++ '))
    following = ''.join(lines[index + 1 : index + 2])
    return _names_file(lines, index) or bool(half and _HUNK_START.match(following))


def _counted_end(lines: list[str], body: int, counts: tuple[int, int]) -> int | None:
    """Return the index after the lines from *body* that a header's *counts* cover, or None if
    the counts end behind none of them."""
    (old, new), index = counts, body
    while (old > 0 or new > 0) and index < len(lines) and lines[index][:1] in _HUNK_TAGS:
        tag = lines[index][:1] or ' '
        old, new, index = old - (tag in ' -'), new - (tag in ' +'), index + 1
    # A "\ No newline" marker may follow the last line that counts.
    while index < len(lines) and lines[index].startswith('\\'):
        index += 1
    return index if old == new == 0 else None


def _lines_end(lines: list[str], index: int) -> tuple[int, int]:
    """Return the index after the lines from *index* on that belong to one hunk, and the one
    after those that can also be text behind the diff: a list or a rule."""
    end = last = index
    while index < len(lines) and lines[index][:1] in _HUNK_TAGS and not _starts_file(lines, index):
        line, beside = lines[index], index == end
        index += 1
        if line.strip(' '):
            last = index
            # Beside the hunk's lines "+ * text" is a block comment's, and "+ text" a list's.
            belongs = beside and (line.startswith('\\') or line[1:3] == ' *')
            if line.startswith(' ') or _CHANGED.match(line) or belongs:
                end = index
    return end, last


def _past_blank(lines: list[str], index: int) -> int:
    """Return the index of the first line from *index* on that is not blank."""
    while index < len(lines) and not lines[index].strip(' '):
        index += 1
    return index


def _hunk_ends(lines: list[str], body: int, counts: tuple[int, int]) -> Iterator[tuple[int, str]]:
    """Yield the indexes where the hunk whose lines start at *body* can end, the best first,
    and with each one why it is in doubt that the hunk ends there, or nothing.

    A hunk ends where its header's *counts* say, unless more of its lines seem to follow: a
    header that counts wrong would lose them. Such a hunk goes by its lines, as ``git apply
    --recount`` reads it, if the file has its context and removed lines. If it doesn't, what
    follows can still be text behind the diff, unless one of its lines is certainly a changed
    one. What the header counts is never text, but for blank lines behind the hunk.

    So where counts and lines disagree the file decides, and no line with a sign is left out
    without a word, unless the counts end before it and it can be a list's, a rule or a heading.
    """
    counted = _counted_end(lines, body, counts)
    # First what follows the counted lines. Then the hunk without its counts, as one that is too
    # high can take in blank lines or the next file's header. All else it counts is the hunk's.
    for begin in [body] if counted is None else [counted, body]:
        end, last = _lines_end(lines, begin)
        ahead = _past_blank(lines, last)
        if counted is not None and begin < counted <= ahead:
            for stop in dict.fromkeys((last, end)):
                if stop < counted <= _past_blank(lines, stop):
                    yield stop, ''
            return
        behind = []  # What stands there until the diff goes on, or its fence ends.
        for index in range(last, len(lines)):
            if _HUNK_OVER.match(lines[index]) or _starts_file(lines, index):
                break
            behind.append(lines[index])
        doubt, text = '', next((line for line in behind if line.strip(' ')), '')
        # A line without a sign may be the hunk's if changed lines follow it, or if it stands
        # right behind the hunk and the header doesn't count without it.
        if any(map(_CHANGED.match, behind)) or (text and begin == body and lines[end] == text):
            doubt = f'{text!r} has no space, + or - in front'
        listed = lines[_past_blank(lines, end) : last]
        inside = ahead < len(lines) and _HUNK_START.match(lines[ahead])
        # The counts win over what can be text, unless they leave out a changed line before it.
        win = begin == counted and not any(map(_CHANGED.match, lines[begin:end]))
        if listed and (inside or any(line.startswith('-') for line in listed)):
            yield last, doubt  # Another hunk follows, or the file has the lines, or it is text.
        elif listed and not win:
            yield last, f'{listed[0]!r} can be one of its lines or text'
        if end > begin and (begin == counted or end == last):
            yield end, doubt
        # A heading behind them looks like a removed line. It is text if no end with it fits.
        beyond = [line for line in lines[begin:end] if line.strip(' ')]
        if win or (begin == counted and len(beyond) == 1 and _HEADING.match(beyond[0])):
            yield counted, ''


def _left_out(
    lines: list[str], index: int, source: list[str], at: int, left: tuple[int, int]
) -> str:
    """Return the line without its sign with which a hunk goes on behind its end, else nothing.

    The hunk was read up to *index* in the patch and *at* in the file. What follows is still the
    hunk's if its lines are the file's next ones, with their space or without, and a changed line
    is among them: a removed one that the file has there, or an added one that the header counts
    (*left* are the old and the new lines it counts beyond the hunk) or that stands beside a line
    with its space. Else it is text. Blanks at a line's end don't count: they get lost as well."""
    lost, spaced, added, (old, new) = '', False, False, left
    for n in range(index, len(lines)):
        line, has = lines[n].rstrip(), source[at].rstrip() if at < len(source) else None
        if _names_file(lines, n) or _HUNK_START.match(line):
            break
        if line == has:  # Also a blank line, which proves nothing.
            lost = lost or line
            old, new, at = old - 1, new - 1, at + 1
        elif line[:1] == ' ' and line[1:] == has:
            if added:
                return lost
            spaced = True
            old, new, at = old - 1, new - 1, at + 1
        elif line[:1] == '+':
            if spaced and _CHANGED.match(line):  # A list's line needs its proof behind it.
                return lost
            new, added = new - 1, added or bool(lost)
        else:
            return lost if line[:1] == '-' and line[1:] == has else ''
        if old == new == 0:
            if added:
                return lost
            spaced = False  # Behind what the header counts, an added line needs new proof.
    return ''


def _hunk_rows(lines: list[str], newline: str) -> list[tuple[str, str]]:
    """Return the tag and the text of each of a hunk's *lines*, an added one with *newline*."""
    rows: list[tuple[str, str]] = []
    for line in lines:
        if not line.startswith('\\'):
            tag, body = (line[0], line[1:]) if line else (' ', '')
            rows.append((tag, body + newline if tag == '+' else body))
        elif rows and rows[-1][0] == '+':  # "\ No newline at end of file" for the line before
            rows[-1] = ('+', _without(rows[-1][1], newline))
    return rows


def _miscounted(label: str, rows: list[tuple[str, str]], counts: tuple[int, int]) -> str:
    """Say how a hunk's *rows* differ from its header's *counts*, or nothing if they don't."""
    has = sum(tag != '+' for tag, _ in rows), sum(tag != '-' for tag, _ in rows)
    if has == counts:
        return ''
    said = f'{label} has {has[0]} old and {has[1]} new lines'
    return f'{said}, but its header counts {counts[0]} and {counts[1]}'


def _apply_hunks(name: str, file: _Lines, lines: list[str], index: int) -> list[_Applied]:
    """Apply the hunks starting at ``lines[index]`` to *file* and return them.

    A hunk goes where :meth:`_Lines.place` finds its context and removed lines: the line its
    header names, or the nearest line where they match when they don't match there. A hunk
    that only adds lines has nothing to find and stays at the line its header names. Which
    lines are the hunk's says :func:`_hunk_ends`.

    Blank lines may stand around hunks. Text after the last hunk is left alone unless it
    starts like a hunk header (``@@``), which makes the patch corrupt.

    Raises:
        ValueError: If no hunk follows the file header, or a hunk is malformed or
            doesn't match.
    """
    source = file.lines
    # Added lines take the file's line ending; the patch's own was stripped with its \r.
    newline = '\r\n' if source and source[0].endswith('\r\n') else '\n'
    edits: list[tuple[int, int, list[str]]] = []
    hunks: list[_Applied] = []
    pos, offset = 0, 0
    index = _past_blank(lines, index)
    while index < len(lines) and (header := _HUNK_HEADER.match(lines[index])):
        counts, body = (int(header[2] or 1), int(header[3] or 1)), index + 1
        label = f'hunk {len(hunks) + 1} ({header[0]})'
        wrong = ''
        for stop, doubt in _hunk_ends(lines, body, counts):
            rows = _hunk_rows(lines[body:stop], newline)
            old = [text for tag, text in rows if tag != '+']
            # A pure insertion (-N,0) goes after line N; any other hunk starts at line N.
            stated = start = max(int(header[1]) - bool(old), 0)
            # Blank lines that the header counts can tell apart the places where the rest fits.
            alone = len(old) < counts[0] and _past_blank(lines, stop) > stop
            if old and (found := file.place(old, stated, pos, offset, alone=alone)) is not None:
                start = found
            if start < pos:
                fault = 'hunks overlap or are out of order'
            elif start > len(source):
                fault = f'hunk starts at line {header[1]}, past the end of the file'
            elif (missed := _first_mismatch(source, old, start)) is not None:
                fault = f'hunk does not match line {missed + 1}'
            elif not old and counts[0]:
                fault = 'hunk only adds lines, and its header does not say after which line'
            elif doubt:
                raise ValueError(f'{name}: {label}: {doubt}')
            else:
                break
            if not wrong:
                miscounted = _miscounted(label, rows, counts)
                wrong = f'{fault}; {miscounted}' if miscounted else fault
        else:
            raise ValueError(f'{name}: {wrong or _miscounted(label, [], counts)}')
        left = counts[0] - len(old), counts[1] - sum(tag != '-' for tag, _ in rows)
        if lost := _left_out(lines, stop, source, start + len(old), left):
            raise ValueError(f'{name}: {label}: {lost!r} has no space, + or - in front')
        if old:
            offset = start - stated
        new: list[str] = []
        pos = start
        for tag, text in rows:
            if tag == '+':
                new.append(text)
                continue
            if tag == ' ':
                new.append(source[pos])
            pos += 1
        edits.append((start, len(old), new))
        miscounted = _miscounted(label, rows, counts)
        hunks.append(_Applied(body, stop, start, len(old), len(new), miscounted))
        index = _past_blank(lines, stop)
    if index < len(lines) and _HUNK_START.match(lines[index]):
        raise ValueError(f'{name}: malformed hunk header {lines[index]!r}')
    if not hunks:
        raise ValueError(f'{name}: no hunk follows the file header')
    file.replace(edits)
    return hunks


_applied_files: set[str] = set()


def apply_patch(patch: str, files: dict[str, str]) -> dict[str, str]:
    """Apply a unified diff to in-memory *files* and return the patched copy.

    Text in, text out: nothing touches the filesystem, and only files already in
    *files* can change (creating, deleting or renaming files isn't supported), so a
    patch can't reach anything the judge didn't hand over. Text around the diff (prose,
    code fences) is ignored.

    A hunk applies at the line its header names when its context and removed lines match
    there. When they don't, it applies at the nearest line where they all match exactly,
    as ``patch`` does, so a miscounted line number doesn't fail a correct diff. Hunks stay
    in order, and one that only adds lines always goes where its header says.

    A header that counts its lines wrong doesn't fail a correct diff either: the hunk then has
    the lines that follow it, as with ``git apply --recount``, if the file has its context and
    removed lines. Otherwise the patch is refused. No line that a header counts is left out,
    unless it is a blank one behind the hunk. Behind the diff, a list, a rule or a mail's end is
    text. A hunk without a file header is refused, unless it only quotes changes that were read
    under the same ``@@`` line. So is a patch from which a line would be left out: a context
    line that lost its space, with changed lines behind it. In a judge's run, stderr names the
    first hunk that was read by its lines.

    Raises:
        ValueError: If the patch has no file diffs, edits an unknown file, creates,
            deletes, renames or copies one, or a hunk doesn't match, belongs to no file or
            leaves in doubt which lines it has.
    """
    patched, miscounted, _ = _patched(patch, files)
    if __name__ == 'deepgym_solution':
        # Identity hunks can revert a mutant to pristine bytes and still need a receipt.
        _applied_files.update(
            file_witness_id(name, text.encode()) for name, text in patched.items()
        )
        if miscounted:
            said = f'Hunks read by their lines, as their header counts wrong: {len(miscounted)}.'
            _say(f'{said} The first: {miscounted[0]}.')
    return {**files, **patched}


def _patched(patch: str, files: dict[str, str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Read *patch* as :func:`apply_patch` does. Return the files that it edits, as it leaves them,
    how the header of each hunk that was read by its lines counts them wrong, and which hunks
    stand behind a blank line. A reader that goes by the counts loses both, or what follows."""
    lines = [_without(_without(line, '\n'), '\r') for line in _LINE.findall(patch)]
    if any(_FILE_OPS.match(line) for line in lines):
        raise ValueError('creating, deleting, renaming or copying files is not supported')
    # One for each file the patch edits, kept for all of its blocks for that file.
    edited: dict[str, _Lines] = {}
    # The lines that were read under each hunk header, and where other headers stand in the text.
    read: dict[str, set[str]] = {}
    strays: list[int] = []
    ends: set[int] = set()  # Where the lines behind the hunks of a file start.
    miscounted: list[str] = []
    apart: list[str] = []
    index = 0
    while index < len(lines) - 1:
        if not _names_file(lines, index):
            if _HUNK_START.match(lines[index]):
                strays.append(index)
            index += 1
            continue
        old, name = _diff_path(lines[index]), _diff_path(lines[index + 1])
        if '/dev/null' in (old, name):
            raise ValueError('creating or deleting files is not supported')
        if old != name:
            raise ValueError(f'patch renames {old!r} to {name!r}; renaming is not supported')
        if name not in files:
            raise ValueError(f'patch edits {name!r}, which is not one of {sorted(files)}')
        if name not in edited:
            edited[name] = _Lines(files[name])
        hunks = _apply_hunks(name, edited[name], lines, index + 2)
        for hunk in hunks:
            read.setdefault(lines[hunk.body - 1], set()).update(lines[hunk.body : hunk.stop])
        miscounted += [f'{name}: {hunk.miscounted}' for hunk in hunks if hunk.miscounted]
        stop = index + 2
        for hunk in hunks:
            if stop < hunk.body - 1:
                apart.append(f'{name}: the hunk {lines[hunk.body - 1]!r} is behind a blank line')
            stop = hunk.stop
        index = hunks[-1].stop
        ends.add(_past_blank(lines, index))
    if not edited:
        raise ValueError('no unified diff found (expected --- a/<file> and +++ b/<file> lines)')
    for index in strays:  # One that repeats only changes that were read is a quote of them.
        below = lines[index + 1 : _lines_end(lines, index + 1)[0]]
        known = read.get(lines[index])
        # Right behind a hunk, a "--- text" above that names no file is a line of the hunk.
        above = lines[index - 1]
        half = _starts_file(lines, index - 1) and not _HEADING.match(above)
        if index - 1 in ends and half and _diff_path(above) not in files:
            known = None
        if known is None or any(line[:1] in ('+', '-') and line not in known for line in below):
            lost = f'the hunk {lines[index]!r}'
            raise ValueError(f'{lost} follows neither a file header nor another hunk')
    return {name: ''.join(file.lines) for name, file in edited.items()}, miscounted, apart


# ---------------------------------------------------------------------------
# Judge side: module proxy over a pipe
# ---------------------------------------------------------------------------


class _Turns:
    """Lets the threads of the verifier in one by one, in the order in which they came. With a lock
    alone, the one that has just left is often the next again, while another waits for all the rest.

    An alarm of the verifier may cut off whoever is in or waits. So only ``with`` holds the locks.
    """

    def __init__(self) -> None:
        self._inside = _RLock()
        self._last = threading.Lock()
        """Which the one that came last holds until it has left."""
        self._here: set[int] = set()
        """The threads that wait or are inside. A signal handler that calls in one of them does not
        wait in line: the one before it may wait for that very thread."""

    def take(self, call: Callable[[], Any]) -> Any:
        """Give what *call* does, when it is its turn."""
        thread = threading.get_ident()
        if thread in self._here:
            with self._inside:
                return call()
        try:
            self._here.add(thread)
            with (mine := threading.Lock()):
                before, self._last = self._last, mine
                with before:
                    pass
                with self._inside:  # If the one before was cut off, another may still be in.
                    return call()
        finally:
            self._here.discard(thread)


class _Replies:
    """What a server writes, line by line, as its reader thread takes it in, then None.

    An alarm of the verifier may cut off whoever waits for one, at any moment. A ``queue.Queue``
    could then stay locked for good. And in Python 3.12 or older, a ``queue.SimpleQueue`` waits for
    the next line without end if a signal comes shortly before its time is up.
    """

    def __init__(self) -> None:
        self._lines: collections.deque[str | None] = collections.deque()
        self._none_is_new = threading.Lock()
        self._none_is_new.acquire()

    def put(self, line: str | None) -> None:
        self._lines.append(line)
        with contextlib.suppress(RuntimeError):  # Nobody has looked since the last one came.
            self._none_is_new.release()

    def get(self, wait: float) -> str | None:
        """Take the next one, which may come within *wait* seconds.

        Raises:
            IndexError: If none does.
        """
        if not self._lines:
            self._none_is_new.acquire(timeout=wait)
        return self._lines.popleft()


class _Runner:
    """One solution-side server process, restarted after a timeout, a crash or a call that an alarm
    of the verifier has cut off.

    The module, and each function and object of it, holds this. Once the verifier has none of them
    any more, the next load ends the process. A verifier that loads the answer anew for each case
    would fill the sandbox otherwise.
    """

    _proc: subprocess.Popen | None = None

    def __init__(self, solution_path: str, files: dict[str, str] | None = None) -> None:
        self._path = solution_path if files is not None else os.path.abspath(solution_path)
        self._files = files
        self._nonce = _TOLD.get('DEEPGYM_CONSULTED')
        self._vouches: str | None = None
        self._judge = 0
        """The process that has started the server. One that it forks has a copy of this."""
        self._meter: _Meter
        self._replies: _Replies
        self._early: dict[int, dict] = {}
        """Replies that came while a signal handler's call waited for its own, or that call did."""
        self._next_id = 0
        self._ready = self._starting = self._sending = False
        """Whether the server has loaded the solution and is at no call now, whether it is being
        started, and whether it may have only a part of a request so far."""
        self.turns = _Turns()
        """For who calls: a server works on one call at a time."""
        self.exports: dict[str, str] = {}
        try:
            _unless_cut_off(self._start_again)
        except BaseException:  # So there is no module that anybody could hold.
            self.close()
            raise
        _modules.add(self)

    def __del__(self) -> None:
        # This may be at any moment, even while the thread has a lock. So the next load ends it.
        if self._is_own():
            _unheld.append(self)

    def _is_own(self) -> bool:
        """Whether there is a server, and this process has started it."""
        return self._proc is not None and self._judge == os.getpid()

    def _start_again(self) -> None:
        """Have a server that is ready. If an alarm of the verifier cuts this off, the next call
        does it again."""
        self._ready, self._starting = False, True
        try:
            if self._is_own():
                if self._proc.poll() is None:
                    self._dead()
                else:  # It keeps its meter, as what it left behind may still be at work.
                    self._proc.stdin.close()
            _until_it_starts(self._start)
            self._ready = True
        finally:
            self._starting = False

    def _start(self) -> None:
        global _consulted
        if _spent():
            raise _marked(TimeoutError, SolutionTimeoutError)('the run is out of time')
        _clock.starts()
        with _launching():
            _fill_standard_files()
            _end_unheld()
            _preflight()
            _start_watcher()
            workdir = _scratch_dir()
            path = self._path
            if self._files is not None:
                # Fresh copies on every (re)start: earlier runs may have rewritten them.
                for rel, text in self._files.items():
                    target = os.path.join(workdir, rel)
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with open(target, 'w', encoding='utf-8') as handle:
                        handle.write(text)
                path = os.path.join(workdir, self._path)
            command = [_python(), *_runtime_argv('--serve', path)]
            if self._files is not None:
                command.append(workdir)
            if _guard:
                command = [_python(), '-I', '-S', '-c', _guard + _EXEC, *command]
            proc = _popen(
                _launch_argv(command, workdir, as_process_1=bool(_guard)),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,  # the launcher's words: the server closes its end
                cwd=workdir,
                env=_launchers_env(),
                start_new_session=True,
            )
            launcher, meter = proc.stderr, _Meter(proc.pid)
            self._judge, self._meter, self._proc = os.getpid(), meter, proc
            try:
                _watch_group(proc.pid)
                # Requests are written without blocking, so a server that stops reading
                # can't hold a call past its deadline (see _write).
                os.set_blocking(proc.stdin.fileno(), False)
                self._replies, self._early = _Replies(), {}
                _thread.start_new_thread(self._read, (proc, self._replies))
            except BaseException:
                with proc.stdout, launcher:
                    self._dead()
                raise
        # The server reports in before it touches the solution, so a failure before that
        # (a launcher that never got Python going) is the machine's until solution code
        # has run (see _launch_failure).
        ready, end = None, time.monotonic() + _LOAD_TIMEOUT_S
        with launcher:  # It has nothing more to say once the server has reported in.
            while _may_yet_start(end):
                with contextlib.suppress(IndexError):
                    ready = self._replies.get(_LOOK_S)
                    break
            if ready != _READY:
                self._dead()
                if _consulted and _is_over():  # earlier calls used up the run
                    raise _marked(TimeoutError, SolutionTimeoutError)('the run is out of time')
                os.set_blocking(launcher.fileno(), False)
                said = launcher.read(2000) or b''
                raise _launch_failure('the solution process did not start', said)
        _clock.started(self._meter)
        _consulted = True
        _announce()
        load: dict[str, Any] = {'op': 'load', 'first': next(_starts) << 32, 'watch': _watched()}
        if self._nonce:
            # Outside a session QA knows the entry file by its bytes as they are loaded.
            self._vouches = None if _session_workspace() else _witness_id(path)
            if self._files is None:
                load['workspace'] = _session_workspace()
            else:
                load['workspace'] = workdir
                if _applied_files and _session_workspace() is None:
                    targets = {
                        file_witness_id(name, source.encode())
                        for name, source in self._files.items()
                    } & _applied_files
                    if targets:
                        load['patch_targets'] = sorted(targets)
        self.exports = self._send(load, _LOAD_TIMEOUT_S)

    @staticmethod
    def _read(proc: subprocess.Popen, replies: _Replies) -> None:
        # Who ends the server can't close it: that would wait for this thread, and what the solution
        # has left behind may hold the other end. Only a start that is cut off may have closed it.
        with contextlib.suppress(ValueError), proc.stdout:
            while raw := proc.stdout.readline(_MAX_MESSAGE):
                replies.put(raw.decode('utf-8', 'replace'))
            replies.put(None)

    def request(self, message: dict) -> Any:
        """Send *message*, restarting the server first if a previous call killed it. Each thread of
        the verifier waits for its turn, or it would take the reply that another one waits for. Its
        time begins with the turn."""
        return _unless_cut_off(lambda: self.turns.take(lambda: self._request(message)))

    def _request(self, message: dict) -> Any:
        if self._starting or self._sending:  # by the thread that a signal handler interrupts
            return _Runner(self._path, self._files).request(message)
        try:
            if not (self._ready and self._is_own() and self._proc.poll() is None):
                self._start_again()
            return self._send(message, _call_timeout())
        except BaseException as exc:
            ends = isinstance(exc, (KeyboardInterrupt, SystemExit))
            if not (self._ready or ends) and _by_a_handler(exc):
                # At once, as the alarm for the next call would count the start too.
                _ask(self._start_again)
            raise

    def _send(self, message: dict, timeout: float) -> Any:
        if _is_over():
            raise _marked(TimeoutError, SolutionTimeoutError)('the run is out of time')
        self._next_id += 1
        message = {**message, 'id': self._next_id}
        try:
            reply, value = self._exchange(message, timeout)
        except BaseException:
            # If an alarm of the verifier has cut it off, the server may still be at it.
            self._ready = self._sending = False
            self._dead()
            raise
        if reply['ok']:
            return value
        said = str(reply.get('type', '')), str(reply.get('message', ''))
        raise _remote_exception(*said, reply['parents'])

    def _exchange(self, message: dict, timeout: float) -> tuple[dict, Any]:
        """The reply to *message*, and the value in it. After any error the server is of no use."""
        request = memoryview((json.dumps(message) + '\n').encode())
        self._sending = len(request) > select.PIPE_BUF  # A smaller one goes out in one piece.
        replies, early = self._replies, self._early

        def answered(wait: float) -> bool:
            nonlocal request
            if request:  # the limit covers sending it too, not just waiting for the reply
                request = request[self._write(request, wait) :]
                self._sending &= bool(request)
            elif message['id'] not in early:
                with contextlib.suppress(IndexError):
                    raw = replies.get(wait)
                    if raw is None:
                        raise SolutionError('the solution process exited during the call')
                    with self._well_formed():
                        read = json.loads(raw)
                        early[read['id']] = read
            return message['id'] in early

        had = self._meter.allow(timeout, answered)
        if had is not None:
            exceeded = f'solution call exceeded {min(had, timeout):.1f}s'
            raise _marked(TimeoutError, SolutionTimeoutError)(exceeded)
        reply, value = early.pop(message['id']), None
        with self._well_formed():
            if reply['ok']:
                value = _decode(reply['value'], lambda tag: _RemoteObject(self, int(tag['$h'])))
                if self._nonce and message['op'] != 'load':
                    for identity in reply.get('called_files', ()):
                        if isinstance(identity, str) and re.fullmatch('[0-9a-f]{64}', identity):
                            _say(f'\n{self._nonce} {identity} call')
                    if self._vouches:  # a call or a value read: the loaded file answered
                        _say(f'\n{self._nonce} {self._vouches} call')
                        self._vouches = None
            elif not all(isinstance(name, str) for name in reply['parents']):
                raise TypeError('the parents of an error are names')
        return reply, value

    @staticmethod
    @contextlib.contextmanager
    def _well_formed() -> Iterator[None]:
        """Read a reply: anything malformed in it is the solution's fault."""
        try:
            yield
        except Exception as exc:
            if _by_a_handler(exc):
                raise
            raise SolutionError(f'malformed reply from the solution: {exc}') from exc

    def _write(self, data: memoryview, wait: float) -> int:
        """Write what fits of *data* to the server's stdin within *wait* seconds, and return how
        many bytes that was.

        A pipe holds about 64 KiB, so a big request to a server that stopped reading
        (stuck or stopped, say) would otherwise block here for good.

        Raises:
            SolutionError: If the server has ended.
        """
        fd = self._proc.stdin.fileno()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_WRITE)
            if not selector.select(wait):
                return 0
        try:
            return os.write(fd, data)
        except BrokenPipeError as exc:
            raise SolutionError('the solution process exited') from exc

    def _dead(self, *, alone: bool = False) -> None:
        if proc := self._proc:
            meter = self._meter
            try:
                _kill(proc, alone=alone)
                _wait_for_the_rest(meter.process_1)
            finally:
                meter.close()  # only now can nothing of it be at work
            proc.stdin.close()
            if self._proc is proc:  # A signal handler may have started another one meanwhile.
                self._proc = None

    def close(self) -> None:
        """End it, and nothing else at work."""
        if self._is_own():
            _ask(self._proc.stdin.close)
            self._dead(alone=True)  # A daemon of another module looks like one that it has left.


_starts = itertools.count(1)
"""Numbers the servers, so that each numbers its objects from another point on. One that is left
from an earlier start never passes for an object of now."""
_modules: weakref.WeakSet[_Runner] = weakref.WeakSet()
"""Those that have loaded, as long as the verifier has something of them."""
_unheld: collections.deque[_Runner] = collections.deque()
"""Those of which it has nothing any more, for the next load to end."""
_FEW = 4
_many = _FEW
"""With so many of them, the next load looks for some that only a cycle still holds."""


def _free_turns() -> None:
    """Let nobody have a turn in a forked process, as it does not have the thread that did."""
    for runner in _modules:
        runner.turns, runner._starting, runner._sending = _Turns(), False, False


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_free_turns)


def _end_unheld() -> None:
    """End each module of which the verifier has nothing any more."""
    global _many
    if looks := len(_modules) >= _many:
        gc.collect()  # Test code that runs in the namespace of a module makes a cycle, say.
    while _unheld:
        with contextlib.suppress(IndexError):  # Another thread has taken the last one.
            _unheld.popleft().close()
    if looks:  # That takes long in a big program, so not again before there are twice as many.
        _many = max(_FEW, 2 * len(_modules))


def _end_modules() -> None:
    """At the judge's own exit, end its modules. All that is left then ends with its watcher."""
    _end_unheld()
    for runner in list(_modules):
        runner.close()


_ENDS = StopIteration, StopAsyncIteration, SystemExit, KeyboardInterrupt, GeneratorExit
"""What ends a loop or a program. In the verifier it would end the verifier's own."""


def _builtin(parents: Iterable[str]) -> tuple[type[Exception], ...]:
    """The builtin types among the *parents* of a class of errors. None if it is under one of
    :data:`_ENDS`."""
    found = [getattr(builtins, name, None) for name in dict.fromkeys(parents)]
    kinds = [kind for kind in found if isinstance(kind, type)]
    if any(issubclass(kind, _ENDS) for kind in kinds):
        return ()
    errors = [kind for kind in kinds if issubclass(kind, Exception) and kind is not Exception]
    # An OSError goes first: Python makes an error that is one too with its __new__ only.
    return tuple(sorted(errors, key=lambda kind: not issubclass(kind, OSError)))


def _remote_exception(name: str, message: str, parents: Iterable[str] = ()) -> SolutionError:
    """Rebuild a builtin exception type by name, as a SolutionError too. Any other (or a type that
    can't be rebuilt from a message) becomes a SolutionError that says its name, and is of the
    builtin types among its *parents* too. One that only means the end of a loop is none of them:
    it would end the verifier's own ``map``."""
    kind = getattr(builtins, name, None)
    rebuilt = None
    ends_a_loop = kind in (StopIteration, StopAsyncIteration)
    if isinstance(kind, type) and issubclass(kind, Exception) and not ends_a_loop:
        rebuilt = _ask(lambda: _marked(kind)(message))
    error = rebuilt or _of_kinds(_builtin(parents), f'{name}: {message}')
    if _cut_off:
        error._excused = True
    return error


class _RemoteCallable:
    def __init__(self, runner: _Runner, target: dict, name: str) -> None:
        self._runner = runner
        self._target = target
        self.__name__ = name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._runner.request(
            {
                'op': 'call',
                'target': self._target,
                'args': _encode(list(args), None),
                'kwargs': _encode(kwargs, None),
            }
        )

    def __repr__(self) -> str:
        return f'<solution callable {self.__name__}>'


class _RemoteObject:
    """An object living in the solution process; attribute access and calls run there. An attribute
    that the verifier sets stays here."""

    def __init__(self, runner: _Runner, handle: int) -> None:
        vars(self).update(_runner=runner, _handle=handle)

    def __getattr__(self, name: str) -> _RemoteCallable:
        if name.startswith('_'):
            raise AttributeError(name)
        return _RemoteCallable(self._runner, {'handle': self._handle, 'attr': name}, name)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        _tell_kept(name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return _RemoteCallable(self._runner, {'handle': self._handle}, 'object')(*args, **kwargs)

    def __repr__(self) -> str:
        return f'<solution object #{self._handle}>'


class _RemoteModule:
    """The solution module as the judge sees it: names known, everything runs remotely. One that
    begins with an underscore is found by who asks for it, and listed nowhere."""

    def __init__(self, runner: _Runner) -> None:
        self._runner = runner

    def __getattr__(self, name: str) -> Any:
        if name.startswith('__'):  # Python itself asks for such names, as to copy the module.
            raise AttributeError(f'solution has no attribute {name!r}')
        kind = self._runner.exports.get(name)
        if kind is None:
            raise _marked(AttributeError)(f'solution has no attribute {name!r}')
        target = {'name': name}
        if kind == 'callable':
            return _RemoteCallable(self._runner, target, name)
        return self._runner.request({'op': 'get', 'target': target})

    def __dir__(self) -> list[str]:
        return sorted(name for name in self._runner.exports if not name.startswith('_'))


def solution_namespace(module: _RemoteModule) -> dict[str, Any]:
    """Names for exec-style test code: every function as a proxy, plus module-level
    values that can be sent cheaply (others are skipped instead of failing the run)."""
    namespace: dict[str, Any] = {}
    for name, kind in module._runner.exports.items():
        if name.startswith('_'):
            continue
        if kind == 'callable':
            namespace[name] = _RemoteCallable(module._runner, {'name': name}, name)
            continue
        try:
            namespace[name] = getattr(module, name)
        except Exception as exc:
            if _by_a_handler(exc):
                raise
    return namespace


def load_solution(solution_path: str) -> _RemoteModule:
    """Import the solution in the isolated domain and return a proxy for it.

    Raises:
        SolutionError: The solution's own import error, also of the type it raised
            (SyntaxError, ImportError, ...), or a TimeoutError if importing takes too long.
    """
    return _RemoteModule(_Runner(solution_path))


def load_files(files: dict[str, str], entry: str) -> _RemoteModule:
    """Import *entry* from *files* in the isolated domain and return a proxy for it.

    For code the judge assembles itself, such as a fixture repo with the model's patch
    applied (see :func:`apply_patch`). The files are written into the isolated
    process's own fresh directory, the only place it can read and write besides its
    runtime, so the entry module can import its siblings. Paths are relative.

    Raises:
        ValueError: If a path is absolute, climbs out with '..', or *entry* isn't in *files*.
        Exception: The code's own import error (SyntaxError, ImportError, ...).
        TimeoutError: If importing takes too long.
    """
    for rel in files:
        parts = rel.replace('\\', '/').split('/')
        if os.path.isabs(rel) or '..' in parts or '' in parts:
            raise ValueError(f'file path {rel!r} must be relative, without ".." or empty parts')
    if entry not in files:
        raise ValueError(f'entry {entry!r} is not one of {sorted(files)}')
    return _RemoteModule(_Runner(entry, dict(files)))


# ---------------------------------------------------------------------------
# Solution side: the server
# ---------------------------------------------------------------------------


def _module_name(path: str) -> str:
    """The name by which Python finds the file at *path*, whose folder is the first it looks in.

    A process that a solution starts anew finds it by that too, as ``joblib`` needs. A file that
    Python doesn't find so, or whose name a module has already, gets one that nothing else has.
    """
    name = os.path.basename(path).partition('.')[0]
    if name != '__init__' and name not in sys.modules:
        found = importlib.util.find_spec(name)
        if found is not None and found.origin == os.path.abspath(path):
            return name
    return 'loaded_solution'


def _serve(solution_path: str, root: str | None = None) -> None:
    """Load the solution and answer calls over the original stdin/stdout pipes.

    With *root* (files from :func:`load_files`), the entry is imported the normal way
    with *root* on the path, so its packages run their ``__init__``, it sits in
    ``sys.modules`` under its dotted name and import cycles resolve; otherwise it is
    imported by its own name (see :func:`_module_name`), with its own directory on the path.

    It exits when the judge closes the pipe, even if the solution left threads
    running, and within half a second of the judge dying mid-call (its parent
    changes), so a server never outlives its run where nothing else would reap it.
    """
    requests = os.fdopen(os.dup(0), 'r', encoding='utf-8')
    replies = os.fdopen(os.dup(1), 'w', encoding='utf-8')
    null = os.open(os.devnull, os.O_RDWR)
    for output in range(3):  # what it prints is lost, and it reads nothing
        os.dup2(null, output)
    handles: dict[int, Any] = {}
    module: Any = None
    calls: _FileCalls | None = None
    reported: set[str] = set()
    patch_targets: set[str] = set()
    # Bound before the solution loads: it may rebind os or time.
    getppid, sleep, exit_now, parent = os.getppid, time.sleep, os._exit, os.getppid()

    def watch_judge() -> None:
        while getppid() == parent:
            sleep(0.5)
        exit_now(1)

    threading.Thread(target=watch_judge, daemon=True).start()
    replies.write(_READY)
    replies.flush()

    def held(handle: int) -> Any:
        if handle not in handles:
            raise ReferenceError(
                'this object is of another module, or its module was started again since'
            )
        return handles[handle]

    def decode(data: Any) -> Any:
        return _decode(data, lambda tag: held(tag['$h']))

    def resolve(target: dict) -> Any:
        if 'handle' in target:
            obj = held(target['handle'])
            return getattr(obj, target['attr']) if 'attr' in target else obj
        return getattr(module, target['name'])

    for line in requests:
        message = json.loads(line)
        called_files: list[str] = []
        try:
            op = message['op']
            if op == 'load':
                # -I leaves the module's own directory off the path.
                if workspace := message.get('workspace'):
                    compiled = _FileCalls(workspace)  # from the source, never from a .pyc
                    calls = compiled if message.get('watch') else None
                    patch_targets = set(message.get('patch_targets', ()))
                if root is None:
                    sys.path.insert(0, os.path.dirname(os.path.abspath(solution_path)))
                    # Entered as by an import, since dataclasses, pickle and others look for it.
                    name = _module_name(solution_path)
                    spec = importlib.util.spec_from_file_location(name, solution_path)
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[name] = module
                    spec.loader.exec_module(module)
                else:
                    # A top-level file named like a module this process already loaded
                    # (json.py, say) would import as that module, not as the file.
                    tops = {_without(entry, '.py') for entry in os.listdir(root)}
                    if taken := sorted(tops & sys.modules.keys()):
                        raise ImportError(
                            f'files {taken} name modules the runtime already loaded; rename them'
                        )
                    name = os.path.splitext(os.path.relpath(solution_path, root))[0]
                    name = _without(name.replace(os.sep, '.'), '.__init__')  # pkg, once
                    sys.path.insert(0, root)
                    module = importlib.import_module(name)
                handles[message['first']] = module
                exports = {
                    name: 'callable' if callable(obj) else 'value'
                    for name, obj in vars(module).items()
                    if not name.startswith('__')
                }
                value = _encode(exports, None)
            else:
                target = resolve(message['target'])
                if op == 'call':
                    args, kwargs = decode(message['args']), decode(message['kwargs'])
                    # After all materialized patch files ran, the receipt is complete.
                    if calls is not None and not (patch_targets and patch_targets <= reported):
                        with calls.observe(patch_targets, reported) as seen:
                            target = target(*args, **kwargs)
                        called_files = sorted(seen - reported)
                        reported.update(seen)
                    else:
                        target = target(*args, **kwargs)
                value = _encode(target, handles)
            reply = {'id': message['id'], 'ok': True, 'value': value}
            if called_files:
                reply['called_files'] = called_files
        except BaseException as exc:  # noqa: BLE001 - every solution failure goes back to the judge
            reply = {
                'id': message.get('id'),
                'ok': False,
                'type': type(exc).__name__,
                'parents': [
                    parent.__name__
                    for parent in type(exc).__mro__[1:]
                    if getattr(builtins, parent.__name__, None) is parent
                ],
                'message': str(exc),
            }
        replies.write(json.dumps(reply) + '\n')
        replies.flush()
    exit_now(0)


def _forward(port: int, judge_socket: str, command: list[str]) -> int:
    """Serve 127.0.0.1:*port* by piping to *judge_socket*, run *command*, return its exit code."""

    def connect() -> socket.socket:
        upstream = socket.socket(socket.AF_UNIX)
        upstream.connect(judge_socket)
        return upstream

    _relay(socket.create_server(('127.0.0.1', port)), connect)
    return subprocess.call(command)


def _watch() -> None:
    """Kill each process group the judge names on stdin once the judge is gone.

    The judge holds the other end of stdin, so it closes however the judge ends: its own
    exit, a crash, or a host that killed it, which runs none of the judge's cleanup. The
    watcher runs in its own session, so a host that kills the judge's process group
    leaves it to finish, and in its own process, so a solution that hogs the interpreter
    (a long C call holds the lock every thread needs) can't stop it. Each second it drops
    groups that are gone; killing an unrelated group would take the system reusing one's
    id within that second.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # At once, as other stops end it.
    groups: set[int] = set()
    seen = False
    pending = b''
    own = os.getpgrp()
    with selectors.DefaultSelector() as selector:
        selector.register(0, selectors.EVENT_READ)
        while True:
            if selector.select(1.0):
                data = os.read(0, 4096)
                if not data:
                    break
                *lines, pending = (pending + data).split(b'\n')
                named = (int(line) for line in lines if line)
                # Never its own group, nor 0 (the same), 1 (on Linux every process it may
                # signal) or a negative id: only a group it was given.
                groups.update(group for group in named if group > 1 and group != own)
                seen = seen or bool(groups)
            groups = {group for group in groups if _group_exists(group)}
    if seen:  # a child that left its group (setsid) is still the sandbox user's
        _sweep_solver_user(*groups)
    for group in groups:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)


def _group_exists(group: int) -> bool:
    """Whether process group *group* still has a process (perhaps a sandbox user's)."""
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _confine(workdir: str, command: list[str]) -> int:
    """Run *command* (a whole judge) in this process's DEEPGYM_ISOLATION sandbox.

    It may write only in *workdir*, sees nothing of the host beyond what the spec
    exposes, and has no network; it keeps this process's working directory. Whatever
    it starts shares that sandbox, so it is told to add no isolation of its own
    (sandbox-exec can't nest): for a judge that might run code in-process (as under
    mutation testing), the sandbox holds the entire run.

    Nothing outlives it on CPU: the judge runs in its own process group, killed when it
    exits or at the run's deadline (plus :data:`_CONFINE_GRACE_S`, inside the host's own
    timeout), and every process of the run inherits a hard CPU limit of about twice the
    run's time, which setsid() doesn't escape. Under bwrap the PID namespace dies with
    the run. sandbox-exec has no such namespace, so there the run reaps itself:
    :data:`_REAP`, inside the sandbox, kills every process the sandbox holds when the
    judge ends or the deadline passes, one that left its session included. The code the
    judge launches there (load_solution and run_solution, allow_subprocess or not) may
    still start no processes, as in a macOS run that isn't confined.

    Returns:
        The judge's exit code, or 124 if it outran the deadline.
    """
    import resource  # Unix only, like the sandboxes this runs in

    env = {key: value for key, value in os.environ.items() if key != 'DEEPGYM_ISOLATION'}
    macos = _isolation()['kind'] == 'macos'
    inner = json.dumps({'kind': 'none', 'no_fork': macos})
    seconds = _remaining()
    limit = None
    if math.isfinite(seconds):
        limit = seconds + _stretch() + _CONFINE_GRACE_S
        cpu = math.ceil(2 * (seconds + _CONFINE_GRACE_S))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    report: tuple[int, ...] = ()
    if macos:
        report = os.pipe()  # _REAP dies in its own kill, so it reports the judge's status here
        reap = [str(report[1]), str(-1 if limit is None else limit)]
        command = [_python(), '-I', '-S', '-c', _REAP, *reap, *command]
        # _REAP keeps the deadline; a second more here backs it up, inside the host's 5.
        limit = None if limit is None else limit + 1
    argv = _launch_argv(command, workdir, {**env, 'DEEPGYM_ISOLATION': inner}, allow_fork=True)
    if '--chdir' in argv:  # bwrap: start where an unconfined judge would, not in workdir
        argv[argv.index('--chdir') + 1] = os.getcwd()
    judge = _popen(argv, report[1:], start_new_session=True)
    try:
        status = judge.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        status = 124
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(judge.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            judge.wait(timeout=5)
    if macos:
        os.close(report[1])
        with open(report[0], 'rb') as pipe:
            status = int(pipe.read() or status)
    return status


if __name__ == '__main__' and sys.argv[1:2] == ['--serve']:
    _serve(sys.argv[2], *sys.argv[3:4])
elif __name__ == '__main__' and sys.argv[1:2] == ['--witness-script']:
    _witness_script(sys.argv[2], sys.argv[3], sys.argv[4:])
elif __name__ == '__main__' and sys.argv[1:2] == ['--forward']:
    sys.exit(_forward(int(sys.argv[2]), sys.argv[3], sys.argv[4:]))
elif __name__ == '__main__' and sys.argv[1:2] == ['--confine']:
    sys.exit(_confine(sys.argv[2], sys.argv[3:]))
elif __name__ == '__main__' and sys.argv[1:2] == ['--watch']:
    _watch()
elif __name__ == '__main__':
    usage = (
        '--serve <solution.py> | --forward <port> <socket> <command...> '
        '| --confine <dir> <command...> | --watch'
    )
    print(f'usage: {shlex.quote(sys.argv[0])} {usage}', file=sys.stderr)
    sys.exit(2)
