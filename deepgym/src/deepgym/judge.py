"""Lay out a verifier run so the solution executes isolated from the judge.

Every run uses three directories:

* judge (private): verifier.py, deepgym_solution.py, test_cases.json, support files
* solution: solution.py (the model's output)
* runtime: the solution-side server, readable by the isolated solution

The verifier reaches the solution only through ``deepgym_solution``
(``load_solution`` / ``run_solution``), which starts it in a separate, isolated
process: a dedicated Linux user in Daytona, ``sandbox-exec`` on macOS, or
``bwrap`` on Linux. The solution can't read the judge directory, the deepgym
package, or the judge's memory, and can't write to the judge's stdout.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import importlib.util
import json
import logging
import marshal
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from deepgym import answer_clock
from deepgym.bwrap_help import BWRAP_PROBE, ON_WINDOWS, bwrap_help
from deepgym.exceptions import SandboxError
from deepgym.folder_links import links_to
from deepgym.image_python import GYM_PYTHON, new_enough
from deepgym.leftovers import delete_folder
from deepgym.local_reads import (
    below,
    linked_programs,
    loader_folders,
    out_of_sight,
    python_trees,
    system_trees,
)
from deepgym.models import Environment
from deepgym.no_result import gives_no_result
from deepgym.sandboxes.setpriv import READ_CAPS, drop_to
from deepgym.solution_runtime import _NOT_ALONE, LOOPBACK_UP, _cpus, lock_over_forks
from deepgym.verifier_template import prepare_verifier, run_first

logger = logging.getLogger(__name__)

RUNTIME_FILE = 'deepgym_solution.py'
RUNTIME_SOURCE = Path(__file__).with_name('solution_runtime.py').read_text(encoding='utf-8')
# Extra seconds past the run's deadline for the verifier to finish and print.
DEADLINE_GRACE_S = 5

SANDBOX_ROOT = '/opt/deepgym'
"""Where judge, runtime and solution files go in a sandbox (see :data:`SANDBOX_SETUP`)."""
SOLVER_USER = 'dgsolver'


def ids_are_exclusive(*users: str) -> str:
    """Return a shell check that each of *users* that exists holds ids no other account has.

    A user's uid and gid must be nonzero, that account's alone, and its only group, so
    dropping to them grants that account's rights and nobody else's. Ruling out root isn't
    enough: a uid or primary gid shared with any other account, or a supplementary group
    the image put the user in (a stray ``shadow:x:42:dgsolver`` line), would carry that
    account's or group's rights too. The passwd gid check catches an account whose primary
    gid has no group entry. The check prints the first user that fails and exits 1.
    """
    return (
        f'for u in {shlex.join(users)}; do '
        'id "$u" >/dev/null 2>&1 || continue; '
        'uid=$(id -u "$u"); gid=$(id -g "$u"); '
        '[ "$uid" != 0 ] && [ "$gid" != 0 ] && '
        '[ "$(getent passwd | cut -d: -f3 | grep -Fcx "$uid")" = 1 ] && '
        '[ "$(getent passwd | cut -d: -f4 | grep -Fcx "$gid")" = 1 ] && '
        '[ "$(getent group | cut -d: -f3 | grep -Fcx "$gid")" = 1 ] && '
        '[ "$(id -Gn "$u")" = "$u" ] '
        '|| { echo "$u is root or shares an id or a group with another account"; exit 1; }; '
        'done'
    )


# How a setup ends that isn't root and can't become root. It names who it runs as, the image's
# USER, which can be a number without an account.
NEEDS_ROOT = """\
me=$(id -un 2>/dev/null) || me=$(id -u)
echo "the image starts as its user $me, and setup needs root. Put USER root right below the last \
FROM in its Dockerfile, and take out the USER lines after it. If the image isn't yours, write a \
Dockerfile with FROM and its name, then USER root. What was installed for $me alone, such as with \
pip, is then missing for the agent and the tests" >&2
exit 1
"""

# Run once per sandbox (Daytona or Apple container), as its default user (root or a sudoer).
# A solver account the image already has is used only if its ids are its own.
SANDBOX_SETUP = f"""
set -e
{READ_CAPS}
[ -z "$(command -v python3)" ] || {new_enough(GYM_PYTHON)}
folders="{SANDBOX_ROOT}/judge {SANDBOX_ROOT}/runtime {SANDBOX_ROOT}/solution {SANDBOX_ROOT}/tmp"
SUDO=
if [ "$(id -u)" != 0 ]; then
  SUDO="sudo -n"
  # A command that setup needs anyway, since a sudo can allow single ones and no other.
  $SUDO mkdir -p $folders 2>/dev/null || {{
{NEEDS_ROOT}}}
fi
id {SOLVER_USER} >/dev/null 2>&1 || \\
  $SUDO useradd --system --no-create-home --shell /usr/sbin/nologin {SOLVER_USER}
{ids_are_exclusive(SOLVER_USER)}
$SUDO mkdir -p $folders
$SUDO chown -R "$(id -u):$(id -g)" {SANDBOX_ROOT}
chmod 755 {SANDBOX_ROOT} {SANDBOX_ROOT}/runtime
chmod 700 {SANDBOX_ROOT}/judge
chmod 755 {SANDBOX_ROOT}/solution
# Judge temp files: the solution user may enter known subdirectories, never list.
chmod 711 {SANDBOX_ROOT}/tmp
# 1 if the solution can get its own (offline) network namespace here.
netns=0
command -v setpriv >/dev/null && $SUDO unshare --net true 2>/dev/null && netns=1
echo "$(id -u) $(id -u {SOLVER_USER}) $(id -g {SOLVER_USER}) $(command -v python3) $netns $no_caps"
"""


class JudgeJob(BaseModel):
    """Everything one verifier run needs."""

    model_config = ConfigDict(frozen=True)

    verifier: str
    """Runnable verifier script (already prepared from the environment's source)."""

    solution: str
    """The model's output, written to solution.py."""

    test_cases: list[dict] | None = None
    support_files: dict[str, str] = Field(default_factory=dict)
    timeout: int = Field(default=30, ge=1)
    stretch: int = Field(default=0, ge=0)
    """Seconds that the run may last past *timeout*, for what its solution waited for a CPU. With
    none, every limit goes by the clock."""
    case_timeout: int = Field(default=10, ge=1)
    env_vars: dict[str, str] | None = None
    patch_driver: bool = False
    """The environment accepts a native patch, so its staged test drivers need call receipts."""
    own_folders: tuple[str, ...] = ()
    """The folders with the environment's own files, by their real paths. No local answer may read
    them; a sandbox does not have them."""
    consulted_mark: str = Field(default_factory=lambda: uuid4().hex)
    """A token the judge prints on stdout once the solution's output is in play (it read
    the solution or started it), so a run that then times out or loses its sandbox is
    the solution's doing. Random per run, so the solution can't print it first."""

    @classmethod
    def for_environment(cls, env: Environment, model_output: str) -> JudgeJob:
        """Build the job for running *model_output* against *env*'s verifier.

        Raises:
            ValueError: If *env* changed since it was made and no longer passes
                :meth:`~deepgym.models.Environment.check_verifier_source`.
        """
        # The support files dict can still change, and model_copy(update=) runs no checks.
        env.check_verifier_source()
        reference = env.reference_solution_path
        source, mode = env.verifier_source, env.verifier_mode
        no_result = gives_no_result(source, mode, env.support_files)
        return cls(
            verifier=prepare_verifier(source, mode, no_result=no_result),
            solution=model_output,
            test_cases=env.test_cases,
            support_files=env.support_files,
            timeout=env.timeout,
            stretch=_stretch(env.timeout),
            case_timeout=env.case_timeout,
            env_vars=env.env_vars,
            patch_driver=reference is not None and reference.suffix == '.diff',
            own_folders=env.own_folders,
        )

    @property
    def host_timeout(self) -> int:
        """Seconds that a host gives the judge, which is to end by itself before."""
        return self.timeout + self.stretch + DEADLINE_GRACE_S

    def judge_files(self) -> dict[str, str]:
        """Files for the private judge directory, keyed by relative path."""
        files = {**self.support_files, 'verifier.py': self.verifier, RUNTIME_FILE: RUNTIME_SOURCE}
        if self.test_cases is not None:
            files['test_cases.json'] = json.dumps(self.test_cases, ensure_ascii=False)
        return files

    def runtime_env(
        self, isolation: dict, runtime_path: str, python: str, solution_dir: str
    ) -> dict[str, str]:
        """Variables telling deepgym_solution how to launch and bound the solution, and the
        verifier's crash guard where the solution is and how to announce consulting it."""
        return {
            'DEEPGYM_WITNESS': '0',  # QA sets another in env_vars
            **(self.env_vars or {}),
            'DEEPGYM_ISOLATION': json.dumps(isolation),
            'DEEPGYM_RUNTIME': runtime_path,
            'DEEPGYM_PYTHON': python,
            'DEEPGYM_STRETCH': str(self.stretch),
            'DEEPGYM_CASE_TIMEOUT': str(self.case_timeout),
            'DEEPGYM_POLICY_DIR': solution_dir,
            'DEEPGYM_CONSULTED': self.consulted_mark,
            'DEEPGYM_PATCH_DRIVER': '1' if self.patch_driver else '0',
            'DEEPGYM_GRADERS': str(int(any(map(_can_judge, self.support_files.values())))),
        }

    def verifier_args(self, judge_dir: str, solution_path: str) -> list[str]:
        """Arguments after ``python``: verifier, solution, and test cases if any."""
        args = [f'{judge_dir}/verifier.py', solution_path]
        if self.test_cases is not None:
            args.append(f'{judge_dir}/test_cases.json')
        return args


def _can_judge(text: str) -> bool:
    """Whether a support file with this *text* can print a verdict: it holds both words of one."""
    return 'score' in text and 'passed' in text


def longest_run(timeout: int) -> int:
    """How many seconds a run with *timeout* may last by the clock.

    The limits of a run and of a call count the time in which the answer could work, not what it
    waited for a CPU that others used. A busy machine takes as long to start an answer with a short
    limit as one with a long one, so every run may last ten seconds more than its *timeout*.
    """
    return max(3 * timeout, timeout + 10)


def _stretch(timeout: int) -> int:
    """How long a run with *timeout* may last past it, for what its solution waited for a CPU. If
    its caller has a deadline, the run still ends before that."""
    left = answer_clock.left() - timeout - DEADLINE_GRACE_S
    return int(max(0, min(longest_run(timeout) - timeout, left)))


# ---------------------------------------------------------------------------
# Local
# ---------------------------------------------------------------------------


_LIMITS = Path('/proc/sys/user')
"""Where Linux says how many namespaces of each kind a user may have."""


def _has_none_for_now(said: str) -> bool:
    """Whether bwrap *said* that the kernel is out of namespaces, which it has again soon: each run
    waits for one. On a hardened server a limit is 0, and bwrap says the same for good."""
    limits = [limit.read_text().strip() for limit in _LIMITS.glob('max_*_namespaces')]
    return bool(re.search('ENOSPC|No space left', said)) and '0' not in limits


@functools.cache
def local_isolation_kind() -> Literal['macos', 'bwrap', 'none']:
    """Pick the strongest sandbox this machine offers for local runs."""
    probes = {
        'macos': ('sandbox-exec', '-p', '(version 1)(allow default)', 'true'),
        'bwrap': BWRAP_PROBE,
    }
    for kind, probe in probes.items():
        if shutil.which(probe[0]) is None:
            continue
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            done = subprocess.run(
                probe,
                capture_output=True,
                timeout=10,
                env={**os.environ, 'LC_ALL': 'C'},
                encoding='utf-8',
                errors='replace',
            )
            # If bwrap was not alone, each judge makes the network of its sandboxes itself.
            works = done.returncode == 0 or _NOT_ALONE in done.stderr
            if works or _has_none_for_now(done.stderr):
                return kind  # type: ignore[return-value]
    return 'none'


def judges_at_once(most: int) -> int:
    """How many judges to start at once on this machine: two for each CPU that this process may
    use, and *most* at the most. An answer that shares a CPU with others takes longer by the clock,
    and its run may last only so long (see :func:`longest_run`). One judge for each would leave a
    CPU idle whenever an answer sleeps or a process starts, and QA took up to 40% longer."""
    return min(most, math.ceil(2 * _cpus()))


ALLOW_UNSANDBOXED_ENV = 'DEEPGYM_ALLOW_UNSANDBOXED'
"""Set to 1 to run local solutions with no sandbox, where none works; they can then read
every file this user can, verifiers and answer keys included."""


def unsandboxed_allowed() -> bool:
    """Whether the user opted in to local runs with no sandbox (:data:`ALLOW_UNSANDBOXED_ENV`)."""
    return os.environ.get(ALLOW_UNSANDBOXED_ENV, '').lower() in ('1', 'true', 'yes')


_runs_root_lock = lock_over_forks()
_runs_root: list[str] = []
if hasattr(os, 'register_at_fork'):  # A child makes its own. Its parent's is not its to remove.
    os.register_at_fork(after_in_child=_runs_root.clear)
_RUNS_PREFIX = 'deepgym_runs_'
_RUNS_LOCK = '.owner.lock'
_MACOS_TEMP = re.compile(r'/private/var/folders/[^/]+/[^/]+/T')
"""The folder for temporary files that macOS gives each user. In a run's folder there, the path of a
socket would be too long. A verifier's ``multiprocessing`` makes one for a manager and for a pool
with a fork server, and only from Python 3.13.6 on does it look for a shorter path itself."""
SHORT_TEMP = os.path.realpath('/tmp')
"""The folder for what needs a shorter path than :data:`_MACOS_TEMP` leaves it."""


def refuse_on_windows() -> None:
    """Raise there, where nothing runs locally. Each way to a local run asks this first."""
    if sys.platform == 'win32':
        raise SandboxError(f'A local run needs macOS or Linux. {ON_WINDOWS}.')


def local_runs_root() -> str:
    """One parent for every local run in this process, unreadable to all solutions.

    Anything else no local solution may read (an approval's snapshot) goes here too.
    It is removed at exit; this process holds a lock in it for life, so a later process
    can tell a root left by one that was killed and remove it (see :func:`_remove_stale_roots`).

    Locked: parallel batch runs must share it.

    Raises:
        SandboxError: On Windows, where nothing runs locally.
    """
    refuse_on_windows()
    import fcntl  # Unix only, like the local sandboxes

    with _runs_root_lock:
        if not _runs_root:
            _remove_stale_roots()
            root = _make_root()
            # Locked before it takes the name another process looks for, so it is never
            # seen unlocked while this process lives. The kernel drops the lock however
            # this process ends; the descriptor stays open until then.
            fd = os.open(f'{root}/.locking', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.rename(f'{root}/.locking', f'{root}/{_RUNS_LOCK}')
            atexit.register(_remove_runs_root)
            _runs_root.append(root)
        return _runs_root[0]


def _make_root() -> str:
    """Make the runs root in the folder for temporary files. If that is macOS's own, make it in
    /tmp instead, where this process may."""
    folder = os.path.realpath(tempfile.gettempdir())
    if _MACOS_TEMP.fullmatch(folder):
        with contextlib.suppress(OSError):
            return tempfile.mkdtemp(prefix=_RUNS_PREFIX, dir=SHORT_TEMP)
    return tempfile.mkdtemp(prefix=_RUNS_PREFIX, dir=folder)


def _remove_runs_root() -> None:
    for root in _runs_root:
        delete_folder(root)


def _remove_stale_roots() -> None:
    """Remove this user's runs roots whose process is gone: killed, it never ran its exit
    cleanup. A root whose lock another process holds, or that has none, is left alone."""
    import fcntl

    for root in (
        *Path(tempfile.gettempdir()).glob(f'{_RUNS_PREFIX}*'),
        *Path(SHORT_TEMP).glob(f'{_RUNS_PREFIX}*'),
    ):
        try:
            if root.is_symlink() or root.stat().st_uid != os.getuid():
                continue
            fd = os.open(root / _RUNS_LOCK, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            continue  # its process is alive
        finally:
            os.close(fd)
        delete_folder(root)


def deepgym_packages() -> list[str]:
    """Every deepgym package a solution's Python could import: this one, and any other
    copy on the import path (an installed wheel next to a source checkout, say)."""
    here = os.path.realpath(Path(__file__).resolve().parent)
    found = (os.path.realpath(Path(entry or os.curdir, 'deepgym')) for entry in sys.path)
    others = [path for path in found if Path(path, '__init__.py').is_file()]
    return list(dict.fromkeys([here, *others]))


def sandbox_python() -> str:
    """This Python, by a path a local sandbox has (see :func:`local_isolation`).

    The sandbox holds the installation's real directories, so an alias outside them (a
    ``~/bin`` link, a profile link) goes by its target. A venv keeps its own directory, by
    its real path, so the venv and its packages stay in use.
    """
    executable = os.path.abspath(sys.executable)
    folder = os.path.realpath(os.path.dirname(executable))
    prefixes = {os.path.realpath(p) for p in (sys.prefix, sys.exec_prefix)}
    if any(Path(folder).is_relative_to(prefix) for prefix in prefixes):
        return os.path.join(folder, os.path.basename(executable))
    return os.path.realpath(executable)


@functools.cache
def _warn_unsandboxed() -> None:
    """Say once per process that local solutions run unsandboxed, so a stray
    :data:`ALLOW_UNSANDBOXED_ENV` never goes unnoticed (results also record it)."""
    logger.warning(
        '%s is set and no sandbox works: local solutions run unsandboxed and can read '
        'every file you can, verifiers included',
        ALLOW_UNSANDBOXED_ENV,
    )


_SECRET_NAME = re.compile(r'KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL', re.IGNORECASE)


@functools.cache
def _warn_secrets_readable_on_macos() -> None:
    """Say once per process when this process holds secret-looking variables: sandbox-exec
    can't stop a local solution reading the environment another of this user's processes
    started with (sysctl KERN_PROCARGS2), this one's included."""
    names = sorted(name for name in os.environ if _SECRET_NAME.search(name))
    if names:
        logger.warning(
            'On macOS a local solution can read the environment this process started with, '
            'which holds %s. For untrusted code, unset them here or use a sandbox provider '
            '(mode="daytona", "docker", ...) or Linux bwrap.',
            ', '.join(names),
        )


def _links(shown: Sequence[str], programs: Iterable[str]) -> list[str]:
    """The links on the way to this Python, to the folders that libraries are loaded from, and to
    the *programs*, that lie in none of the *shown* paths, such as uv's link of a minor version,
    which the python of an environment from uv leads through. bwrap makes each one again as a link
    alone, so what lies beside it stays hidden. Each is named once, as bwrap before 0.9 refuses a
    link that is there: the way passes one twice where the home folder is a link, as uv's own links
    hold whole paths. A link that a shown path goes through, such as a /nix above /nix/store, is
    left out: bwrap makes a folder there."""
    # The way as it was given too: a Python that pyenv built looks for its library there.
    ways = sandbox_python(), os.path.abspath(sys.executable), *loader_folders(), *programs
    way = dict.fromkeys(str(link) for path in ways for link in links_to(Path(path)))
    return [
        link for link in way if not any(below(link, path) or below(path, link) for path in shown)
    ]


_in_turn = lock_over_forks()
"""Runs look up in turn what their sandboxes show and hide. That asks the system some 700 times, and
at each of them Python may go on with another thread: 16 runs that started at once waited 0.2 s
each."""


@functools.lru_cache(maxsize=1)
def _compiled(source: str) -> bytes:
    """What Python keeps in ``__pycache__`` of a module with this *source* (PEP 552). It takes that
    only if it is of its own version, and if the hash in it is that of the source beside it."""
    data = source.encode('utf-8')
    with_hash = (0b11).to_bytes(4, 'little')
    head = importlib.util.MAGIC_NUMBER + with_hash + importlib.util.source_hash(data)
    return head + marshal.dumps(compile(data, RUNTIME_FILE, 'exec', dont_inherit=True, optimize=0))


def _write_compiled(*folders: str) -> dict[str, str]:
    """Put the compiled runtime beside its source in each of these *folders* of a run, and return
    the variable that tells the judge so. Two or three processes of each run load the runtime, and
    each would need 20 ms of CPU time to compile it."""
    with _in_turn:  # of many runs that begin at once, the first compiles it for all
        compiled = _compiled(RUNTIME_SOURCE)
    name = f'{Path(RUNTIME_FILE).stem}.{sys.implementation.cache_tag}.pyc'
    for folder in folders:
        (cache := Path(folder, '__pycache__')).mkdir(exist_ok=True)
        (cache / name).write_bytes(compiled)
    return {'DEEPGYM_COMPILED': '1'}


def local_isolation(expose: list[str], own: Sequence[str] = ()) -> dict:
    """Isolation spec for a local run: what its solution may read.

    Only what programs need of the operating system and of this Python (see
    :mod:`deepgym.local_reads`), and this run's own *expose* directories. Every deepgym package
    stays unreadable even inside those, and so do the folders *own*, which hold the files of the
    environment itself.

    Raises:
        SandboxError: On Windows, if this machine has no working sandbox-exec or bwrap, unless
            :data:`ALLOW_UNSANDBOXED_ENV` is set, or if one of *own* can't be hidden.
    """
    refuse_on_windows()
    kind = local_isolation_kind()
    if kind == 'none':
        if unsandboxed_allowed():
            _warn_unsandboxed()
            return {'kind': 'none'}
        raise SandboxError(
            'No working sandbox-exec or bwrap on this machine, so a local solution could '
            f'read every file you can, its verifier included. {bwrap_help()}, '
            f'use a sandbox provider (mode="docker", "daytona", ...), or set '
            f'{ALLOW_UNSANDBOXED_ENV}=1 to run it unsandboxed anyway.'
        )
    if kind == 'macos':
        _warn_secrets_readable_on_macos()
    with _in_turn:
        read = system_trees(kind)
        # Under sandbox-exec an answer starts no program.
        programs = linked_programs(read, own) if kind == 'bwrap' else {}
        read += dict.fromkeys(programs.values())
        read += python_trees(read)
        if kind == 'bwrap':
            read += _links(read, programs)
        hide = [*deepgym_packages(), *out_of_sight(own, read)]
    return {'kind': kind, 'read': read + expose, 'hide': hide}


# What an unconfined local verifier keeps of the host's environment: where its tools are, its
# home and locale. Not the rest (provider keys, tokens): on macOS the solution it starts can
# read what the verifier was started with from its process arguments (KERN_PROCARGS2).
_LOCAL_JUDGE_KEEP = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TERM', 'TZ')
_FROM_THE_START = ('PYTHON', 'LD_', 'DYLD_', 'OBJC_', 'MALLOC_', 'GLIBC_')
"""How the variables begin that Python, the system's loader and its libraries look at only as a
process starts."""

# A local verifier begins with these lines. They do nothing in a child that multiprocessing spawns,
# which runs them again, as it has the variables already.
_TAKE_VARIABLES = """\
import json as _dg_json
import os as _dg_os

if "DEEPGYM_ENV_FILE" in _dg_os.environ:
    _dg_path = _dg_os.environ.pop("DEEPGYM_ENV_FILE")
    with open(_dg_path, encoding="utf-8") as _dg_file:
        _dg_os.environ.update(_dg_json.load(_dg_file))
    _dg_os.remove(_dg_path)
"""


def _hand_over(variables: dict[str, str], folder: str, *early: str) -> dict[str, str]:
    """Leave *variables* for the judge in a file in *folder*, which it deletes as it begins. Return
    what to start it with: the path of that file, and the variables that it needs from the start.
    *early* says how the names of more of those begin."""

    def at_once(name: str) -> bool:
        first = name in _LOCAL_JUDGE_KEEP or name.startswith((*_FROM_THE_START, *early))
        return first and not _SECRET_NAME.search(name)

    start = {name: value for name, value in variables.items() if at_once(name)}
    later = {name: value for name, value in variables.items() if name not in start}
    path = Path(folder, 'variables.json')
    path.write_text(json.dumps(later), encoding='utf-8')
    return {**start, 'DEEPGYM_ENV_FILE': str(path)}


@contextlib.contextmanager
def local_judge(
    job: JudgeJob, *, confined: bool = False
) -> Iterator[tuple[list[str], dict[str, str], str]]:
    """Materialize *job* under the hidden runs root; yield (argv, env, cwd) for the judge.

    Sibling runs (e.g. other rollouts in a GRPO batch) can't read each other's
    judge files, solutions, or scratch: they all live under the hidden root.

    *confined* also sandboxes the judge itself, for verifiers that might run code
    in-process (mutation testing). The whole run goes inside one sandbox-exec or bwrap
    sandbox: it writes only to the run's temp directory, sees nothing of the host
    beyond the Python install and this run, has no network and gets a minimal
    environment. The solution then runs in plain child processes inside it, since
    sandbox-exec can't nest: the host is protected from everything in the run, but
    the solution is not kept from the judge's files, so use this only for code that
    isn't adversarial, such as mutants of a reference. The run's processes are torn
    down with it and CPU-capped (see the runtime's ``--confine``).

    Raises:
        SandboxError: If *confined* but this machine has no sandbox-exec or bwrap.
    """
    run_dir = tempfile.mkdtemp(dir=local_runs_root())
    judge_dir, runtime_dir, solution_dir, tmp_dir = (
        f'{run_dir}/{part}' for part in ('judge', 'runtime', 'solution', 'tmp')
    )
    for path in (judge_dir, runtime_dir, solution_dir, tmp_dir):
        os.mkdir(path)
    try:
        files = job.judge_files() | {'verifier.py': run_first(job.verifier, _TAKE_VARIABLES)}
        for rel, content in files.items():
            target = Path(judge_dir, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding='utf-8')
        runtime_path = f'{runtime_dir}/{RUNTIME_FILE}'
        Path(runtime_path).write_text(RUNTIME_SOURCE, encoding='utf-8')
        solution_path = f'{solution_dir}/solution.py'
        Path(solution_path).write_text(job.solution, encoding='utf-8')
        judge = [sys.executable, *job.verifier_args(judge_dir, solution_path)]
        if confined and local_isolation_kind() == 'none':  # never unsandboxed, opt-in or not
            raise SandboxError('confining the judge needs sandbox-exec or bwrap')
        shown = [run_dir] if confined else [runtime_dir, solution_dir]
        isolation = local_isolation(shown, job.own_folders)
        # Not without a sandbox: the solution could write there.
        sandboxed = isolation['kind'] != 'none'
        compiled = _write_compiled(judge_dir, runtime_dir) if sandboxed else {}
        # Only now: waiting until other runs have looked up theirs is not this run's time. Nor is
        # what the judge takes to start, so it sets the deadline again by its limit.
        deadline = {
            'DEEPGYM_DEADLINE': str(time.time() + job.timeout),
            'DEEPGYM_LIMIT': str(job.timeout),
            'TMPDIR': tmp_dir,
            'DEEPGYM_SCRATCH': tmp_dir,
            **compiled,
        }
        # The judge's own notes, where it may write and its solution may not.
        deadline['DEEPGYM_NOTES'] = tmp_dir if confined else judge_dir
        python = sandbox_python()
        variables = job.runtime_env(isolation, runtime_path, python, solution_dir) | deadline
        if confined:
            path = os.environ.get('PATH', os.defpath)
            # The confiner reads the judge's own as it starts.
            env = {'PATH': path, **_hand_over(variables, tmp_dir, 'DEEPGYM_')}
            confine = [sys.executable, '-I', '-B', runtime_path, '--confine', tmp_dir]
            yield [*confine, python, *judge[1:]], env, judge_dir
            return
        # Verifier temp files (and solution scratch dirs) stay inside this run.
        kept = {name: os.environ[name] for name in _LOCAL_JUDGE_KEEP if name in os.environ}
        env = {'PATH': os.defpath, **kept, **_hand_over(variables, tmp_dir)}
        yield judge, env, judge_dir
    finally:
        delete_folder(run_dir)


# ---------------------------------------------------------------------------
# Sandboxes (Daytona, Apple container)
# ---------------------------------------------------------------------------


# Runs as root in the solution's fresh network namespace: bring loopback up (it starts
# down and slim images have no `ip`), then exec the rest of the command, which drops root.
# Its working directory is the solution's, so it runs with `python -I -S` (no cwd, site
# or PYTHON* variables on the import path) and execs with a fixed PATH and nothing else.
_LOOPBACK_UP_THEN_EXEC = f"""{LOOPBACK_UP}
os.execvpe(sys.argv[1], sys.argv[1:], {{'PATH': '/usr/sbin:/usr/bin:/sbin:/bin'}})
"""


# The line that SANDBOX_SETUP ends with. An image may greet in front of it. A sandbox may return
# stderr behind it, where useradd warns of an image without /usr/sbin/nologin, such as Alpine's.
_SETUP_SAID = re.compile(r'^(\d+) (\S+) (\S+) (\S*) ([01]) (\S+)$', re.MULTILINE)


def sandbox_isolation(setup_output: str, *, require_offline: bool = False) -> tuple[dict, str]:
    """Turn SANDBOX_SETUP's output into (isolation spec, python path).

    The solution runs as the unprivileged solver user with every capability
    dropped and no-new-privs (a setuid binary can't regain root) and, where the
    sandbox allows it, in its own network namespace (loopback only: no internet,
    no host). ``own_network`` in the spec says it got one.

    Raises:
        SandboxError: If the solver's uid or gid is root or unreadable, or the judge's
            own uid (the solution could then read the judge's private files), if the image has
            no python3, or if *require_offline* is set but the sandbox can't make that namespace.
    """
    if not (said := _SETUP_SAID.findall(setup_output)):
        raise SandboxError(f'The judge setup gave no users: {setup_output}')
    judge_uid, uid, gid, python, netns, no_caps = said[-1]
    if not python:
        raise SandboxError('The image has no python3, which runs the verifier')
    # SANDBOX_SETUP proved the ids exclusive; this guards the parse before it reaches setpriv.
    # Only sandbox_judge_by_name passes the solver's name instead.
    if not all(v == SOLVER_USER or (v.isdecimal() and int(v) > 0) for v in (uid, gid)):
        raise SandboxError(f'Refusing to run the solution as root or an unknown id: {uid}:{gid}')
    if uid == judge_uid:
        raise SandboxError(f'Refusing to run the solution as the same user as the judge: {uid}')
    if require_offline and netns != '1':
        raise SandboxError(
            'Cannot cut the solution off the network here; the image needs util-linux '
            '(unshare, setpriv)'
        )
    drop = drop_to('setpriv', uid, gid, no_caps)
    offline: list[str] = []
    if netns == '1':
        offline = ['unshare', '--net', '--', python, '-I', '-S', '-c', _LOOPBACK_UP_THEN_EXEC]
    if judge_uid == '0':
        prefix = [*offline, *drop]
    elif offline:
        prefix = ['sudo', '-n', *offline, *drop]
    else:
        prefix = ['sudo', '-n', '-u', SOLVER_USER, '--']
    isolation = {'kind': 'user', 'prefix': prefix, 'own_network': netns == '1'}
    if uid.isdecimal():
        isolation['uid'] = int(uid)
    return isolation, python


def sandbox_uploads(job: JudgeJob) -> list[tuple[bytes, str]]:
    """(content, sandbox path) pairs for the judge, runtime, and solution files."""
    uploads = [
        (content.encode('utf-8'), f'{SANDBOX_ROOT}/judge/{rel}')
        for rel, content in job.judge_files().items()
    ]
    uploads.append((RUNTIME_SOURCE.encode('utf-8'), f'{SANDBOX_ROOT}/runtime/{RUNTIME_FILE}'))
    uploads.append((job.solution.encode('utf-8'), f'{SANDBOX_ROOT}/solution/solution.py'))
    return uploads


def sandbox_judge(
    job: JudgeJob, setup_output: str, *, require_offline: bool = False, workdir: str | None = None
) -> tuple[str, dict[str, str]]:
    """Return (bash command, env) that run the verifier inside the sandbox.

    Args:
        job: The verifier and its limits.
        setup_output: What SANDBOX_SETUP printed in the sandbox.
        require_offline: Refuse a sandbox that can't cut the solution off the network.
        workdir: The agent's work directory, when the verifier grades the files left there
            (a session's final verifier) instead of a solution file: it then runs in that
            folder with no arguments, and reading the folder counts as consulting the
            agent's output.

    Raises:
        SandboxError: If *require_offline* is set but the solution can't be cut off the network.
    """
    isolation, python = sandbox_isolation(setup_output, require_offline=require_offline)
    judge_dir = f'{SANDBOX_ROOT}/judge'
    solution_dir = f'{SANDBOX_ROOT}/solution'
    runtime_path = f'{SANDBOX_ROOT}/runtime/{RUNTIME_FILE}'
    if workdir is None:
        args = job.verifier_args(judge_dir, f'{solution_dir}/solution.py')
    else:
        args = [f'{judge_dir}/verifier.py']
    # The solver must read its solution and the runtime, whatever umask root moved them in
    # under (a sudoer image's `Defaults umask=0077` leaves them root's alone), even with no
    # solution file (an exported Harbor task whose agent wrote none).
    command = (
        f'chmod -R a+rX {SANDBOX_ROOT}/runtime {solution_dir} && umask 077 && '
        f'cd {shlex.quote(workdir or judge_dir)} && '
        f'DEEPGYM_LIMIT={job.timeout} '
        f'exec {shlex.quote(python)} {shlex.join(args)}'
    )
    env = job.runtime_env(isolation, runtime_path, python, workdir or solution_dir)
    # Private temp dir + umask 077: the judge's own temp files stay unreadable to the
    # solution; run_solution shares only the directories it hands over.
    env['TMPDIR'] = f'{SANDBOX_ROOT}/tmp'
    env['DEEPGYM_NOTES'] = judge_dir
    return f'bash -c {shlex.quote(command)}', env


def sandbox_judge_by_name(job: JudgeJob, workdir: str | None = None) -> tuple[str, dict[str, str]]:
    """Return :func:`sandbox_judge`'s (command, env) for a root shell that runs
    SANDBOX_SETUP itself, so its output isn't known here (an exported Harbor task).

    The solver is named rather than numbered (setpriv takes either) and gets no network
    namespace of its own: the sandbox itself must be offline. Its prefix holds the name of the
    setup's ``$no_caps`` in place of what the kernel there has. *workdir* is as in
    :func:`sandbox_judge`.
    """
    setup = f'0 {SOLVER_USER} {SOLVER_USER} python3 0 $no_caps'
    return sandbox_judge(job, setup, workdir=workdir)
