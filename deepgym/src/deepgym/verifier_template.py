"""Turn any verifier source into a runnable script that prints the JSON protocol.

Three verifier shapes are supported, picked by ``Environment.verifier_mode``
or detected by parsing the source (never by text search):

* ``script``: a full program with an ``if __name__ == '__main__':`` block that
  prints protocol JSON itself. Run as-is.
* ``verify_function``: a module defining ``verify(solution_path, test_cases_path=None)``
  without a main block. Its return value is normalized.
* ``body``: the body of a function taking ``(solution_path, test_cases_path)``.
  Its return value is normalized; ``from __future__`` imports are hoisted.

Normalized output: one JSON object on stdout; exit 0 passed, 1 failed, 2 verifier error.
A number passed from 0.5 on, a dict without ``passed`` with full marks only. numpy's
numbers and bools count as Python's own (see :mod:`deepgym.return_values`).
A return value that isn't a float, bool or dict, or a dict whose ``passed`` or
``truncated`` isn't a bool, is a verifier error, or the solution's judged 0
(``solution_error``) once its output is in play. So is no result at all, unless the source
shows that no solution can get one (see :mod:`deepgym.no_result`): then it is a verifier error.
In every shape, an uncaught exception overrides whatever was printed before it (see
:func:`guard_crashes`).
"""

from __future__ import annotations

import ast
import io
import textwrap
from typing import Literal

from deepgym.models import VerifierMode
from deepgym.own_print import OWN_VERDICT
from deepgym.return_values import READ_RETURNED

ResolvedMode = Literal['script', 'verify_function', 'body']

NO_VALID_VERDICT = 'The judge gave no valid verdict after the solution ran'
"""What the details of a judged 0 begin with if the verifier's result could not be read."""

# The kinds of node that a string can be; the last one is new in Python 3.14.
_STRINGS = (ast.Constant, ast.JoinedStr, getattr(ast, 'TemplateStr', ast.JoinedStr))

# Session gyms keep this text (see as_session_env), and traces and screens hold its hash. So it
# never changes. What a run needs to be different goes into _OWN_REPORT.
_REPORT = textwrap.dedent('''\
    import json as _dg_json
    import math as _dg_math
    import os as _dg_os
    import sys as _dg_sys
    import traceback as _dg_traceback


    class _DgInvalidScore(ValueError):
        """The verifier returned NaN, inf, or a score or case score outside [0, 1]."""


    def _dg_sub_score(value, what, bounded):
        """*value* as a float: a finite number, within [0, 1] (up to float noise) if *bounded*.

        The float is what gets printed, so the host never reads the value differently.
        """
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise _DgInvalidScore(f"{what} {value!r} is not a number") from None
        if not _dg_math.isfinite(number) or bounded and not -1e-6 <= number <= 1 + 1e-6:
            raise _DgInvalidScore(f"invalid {what} {value!r}")
        return number


    def _dg_report(run):
        """Run the verifier, normalize its result to the protocol, print it, and exit.

        A crash inside *run* is left to the crash guard, which knows whether the solution ran.
        """
        solution_path = _dg_sys.argv[1] if len(_dg_sys.argv) > 1 else "solution.py"
        test_cases_path = _dg_sys.argv[2] if len(_dg_sys.argv) > 2 else None
        if test_cases_path is None:
            result = run(solution_path)
        else:
            result = run(solution_path, test_cases_path)
        exit_code = 0
        try:
            # bool before int/float: bool is a subclass of int.
            if isinstance(result, bool):
                output = {"score": 1.0 if result else 0.0, "passed": result, "details": None}
            elif isinstance(result, (int, float)):
                output = {
                    "score": float(result),
                    "passed": float(result) >= 0.5,
                    "details": None,
                }
            elif isinstance(result, dict):
                output = {
                    "score": float(result.get("score", 0.0)),
                    "passed": result.get("passed", False),
                    "details": result.get("details", None),
                    "truncated": result.get("truncated", False),
                }
                # bool("false") is True, so only a real bool may claim a pass or a cut-off.
                for flag in ("passed", "truncated"):
                    if not isinstance(output[flag], bool):
                        raise TypeError(f"{flag} must be True or False, not {output[flag]!r}")
                for key in ("reward_components", "metrics", "seed", "cases", "error_type"):
                    if key in result:
                        output[key] = result[key]
                if "passed" not in result:
                    # Less than full marks may be for a part of the work. The mark is for
                    # `deepgym check` and compare.
                    output["passed"] = output["score"] >= 1 - 1e-6
                    output["metrics"] = {**(output.get("metrics") or {}), "passed_from": "score"}
            else:
                raise TypeError(
                    f"the verifier returned {type(result).__name__}; "
                    "expected a float, bool or dict"
                )
            output["schema_version"] = "1.0"
            # Clamp only float noise. NaN fails this check too; never turn it into reward.
            if not -1e-6 <= output["score"] <= 1 + 1e-6:
                raise _DgInvalidScore(f"invalid score {output['score']!r}; must be in [0, 1]")
            # Sub-scores too, as the host checks them, so one the solution's output made
            # invalid is its judged 0 here rather than a run with no verdict there.
            for case in output.get("cases") or ():
                if not isinstance(case, dict):
                    raise _DgInvalidScore(f"case {case!r} is not an object")
                if "score" in case:
                    case["score"] = _dg_sub_score(case["score"], "case score", True)
            if output.get("reward_components") is not None:
                output["reward_components"] = {
                    name: _dg_sub_score(value, f"reward component {name!r}", False)
                    for name, value in output["reward_components"].items()
                }
            output["score"] = max(0.0, min(1.0, output["score"]))
            output.setdefault("truncated", False)
            # A line of its own, even after a partial line the verifier left unterminated.
            print("\\n" + _dg_json.dumps(output))
            exit_code = 0 if output["passed"] else 1
        except Exception as e:
            if _dg_consulted():  # the solution's output made the result invalid: its fault
                report = {"details": f"Invalid result from the solution: {e}"}
                report, exit_code = {**report, "error_type": "solution_error"}, 1
            elif isinstance(e, (_DgInvalidScore, OverflowError)):  # a score no float holds
                report = {"details": f"Verifier error: {e}", "error_type": "invalid_score"}
                exit_code = 2
            else:
                details = (
                    f"Verifier error: {type(e).__name__}: {e}\\n{_dg_traceback.format_exc()}"
                )
                report, exit_code = {"details": details, "error_type": "runtime_error"}, 2
            output = {"schema_version": "1.0", "score": 0.0, "passed": False, "truncated": False}
            print("\\n" + _dg_json.dumps({**output, **report}))
        # os._exit skips buffer flushing.
        _dg_sys.stdout.flush()
        _dg_os._exit(exit_code)
''')

_OWN_REPORT = (
    _REPORT.replace('print(', '_dg_say(')
    .replace('Invalid result from the solution', NO_VALID_VERDICT)
    .replace(
        '    exit_code = 0\n    try:',
        '    if result is None:\n        _dg_no_result()\n    exit_code = 0\n    try:\n'
        '        result = _dg_read(result)',
    )
)
"""What :func:`guard_crashes` puts in its place, so the host knows the line it prints, and says what
to write to the author of a verifier that ended without a result."""

_NO_RESULT = '''\
def _dg_no_result():
    """Report that the verifier ended without a result, and exit."""
    by_solution = _dg_consulted()
    output = {
        "schema_version": "1.0",
        "score": 0.0,
        "passed": False,
        "truncated": False,
        "error_type": "solution_error" if by_solution else "verifier_error",
        "details": (NO_VALID_VERDICT if by_solution else "Verifier error")
        + ": the verifier ended without a result. End it with a `return`, as in `return 1.0 if ok "
        "else 0.0`, or define `verify(solution_path)` that returns one; a verdict that it prints "
        "counts only under `if __name__ == '__main__':`.",
    }
    _dg_say("\\n" + _dg_json.dumps(output))
    # os._exit skips buffer flushing.
    _dg_sys.stdout.flush()
    _dg_os._exit(1 if by_solution else 2)


'''.replace('NO_VALID_VERDICT', repr(NO_VALID_VERDICT))
"""Goes in front of :data:`_OWN_REPORT`."""

_BODY_TEMPLATE = '''\
{future}#!/usr/bin/env python3
"""DeepGym verifier wrapper. Ensures structured JSON output."""
import os
import sys
import json
import traceback


def _run_verifier(solution_path, test_cases_path=None):
    """User verification logic."""
{body}


{report}

if __name__ == "__main__":
    _dg_report(_run_verifier)
'''

_VERIFY_FUNCTION_TEMPLATE = """\
{source}


{report}

if __name__ == "__main__":
    _dg_report(verify)
"""

# Python exits 1 on an uncaught exception, which is also the protocol's "failed" code, so a
# verifier that printed a score and then crashed would keep that score. This hook never
# trusts what was printed. Once the policy's output is in play (a solution process started,
# or the verifier opened one of the policy's files, see DEEPGYM_POLICY_DIR), the crash came
# from handling it, so it is the policy's failure: a judged 0 (exit 1; error_type
# solution_timeout when the solution ran out of time, else solution_error), or a solution
# could dodge its score by breaking the verifier. Before that, it is the verifier's own
# failure, or the machine's (a LaunchError: sandbox_error, or sandbox_full for a full disk,
# which a session charges to an agent that has acted): no verdict (exit 2). Either way
# the hook prints the last protocol line. SystemExit raised from an excepthook still runs
# atexit handlers; a deliberate sys.exit() never reaches it.
_CRASH_GUARD = '''\
import atexit as _dg_atexit
import fcntl as _dg_fcntl
import json as _dg_json
import os as _dg_os
import re as _dg_re
import stat as _dg_stat
import sys as _dg_sys
import time as _dg_time
import traceback as _dg_traceback


def _dg_leads_to(there=1):
    """What *there* leads to at this moment, a descriptor of this process or a path. "" if nobody
    can tell."""
    try:
        file = _dg_os.stat(there)
        return f"{file.st_dev} {file.st_ino}"
    except Exception:  # It is closed, or the verifier has put something in the place of os.stat.
        return ""


# The run's limit starts here. What a busy machine took to start this process is not its time. It
# is taken out, as a child that multiprocessing spawns runs these lines again: it has what is left.
_dg_first = "DEEPGYM_LIMIT" in _dg_os.environ and _dg_os.getpid()
if _dg_first:
    _dg_limit, _dg_began = float(_dg_os.environ.pop("DEEPGYM_LIMIT")), _dg_time.time()
    _dg_os.environ["DEEPGYM_BEGAN"] = str(_dg_began)
    _dg_os.environ["DEEPGYM_DEADLINE"] = str(_dg_began + _dg_limit)
    _dg_os.environ["DEEPGYM_FIRST"] = str(_dg_os.getpid())
    _dg_os.environ["DEEPGYM_STDOUT"] = _dg_leads_to()  # What the host reads.
    _dg_os.environ["DEEPGYM_STDERR"] = _dg_leads_to(2)
    if _dg_os.environ["DEEPGYM_STDOUT"] and _dg_stat.S_ISREG(_dg_os.stat(1).st_mode):
        # Another process may write there too (_dg_tell_past), and neither over the other's text.
        _dg_flags = _dg_fcntl.fcntl(1, _dg_fcntl.F_GETFL) | _dg_os.O_APPEND
        _dg_fcntl.fcntl(1, _dg_fcntl.F_SETFL, _dg_flags)

# What this run is told, for deepgym_solution too: the verifier may clear its environment before it
# loads that.
_dg_told = {k: v for k, v in _dg_os.environ.items() if k == "PATH" or k.startswith("DEEPGYM_")}

# Each process that the verifier starts is told the same, by a note beside the run's
# deepgym_solution. It is written once, before there is any of them. The mark is not in it: who has
# the verifier's environment tells the host, or a fork of the verifier.
_dg_notes = _dg_told.get("DEEPGYM_NOTES")
if _dg_first and _dg_notes and any(
    _dg_os.path.exists(f"{_dg_notes}/{name}") for name in ("deepgym_solution.py", ".told")
):
    _dg_file = open(f"{_dg_notes}/.told", "w", encoding="utf-8")
    try:
        with _dg_file:
            _dg_json.dump({k: v for k, v in _dg_told.items() if k != "DEEPGYM_CONSULTED"}, _dg_file)
    except OSError:
        pass  # The disk is full, so no answer starts. With an empty note none does so later either.

# Where the policy's output lives (the solution, a session's work directory, the file with
# an agent's final reply): opening a file there, listing a folder there or starting a
# program there (a session verifier's own working folder is the agent's) counts as
# consulting it, as starting the solution through deepgym_solution does.
_dg_policy = tuple(
    _dg_os.path.join(path, "")
    for entry in (
        *_dg_os.environ.get("DEEPGYM_POLICY_DIR", "").split(_dg_os.pathsep),
        _dg_os.environ.get("DEEPGYM_FINAL_REPLY", ""),
    )
    if entry
    for path in {entry, _dg_os.path.realpath(entry)}
)
_dg_touched = False
# By the first of these bytes, which both have, a fork of this process says that it consulted the
# policy by exec: only the fork sees which program it becomes. By the second, either says that it
# has opened a database there, and by the third that it has opened one that can fail though the work
# is right: one of its own, or one there that it may be unable to read.
try:
    import mmap as _dg_mmap
    _dg_word = _dg_mmap.mmap(-1, 3)
except Exception:  # Debian's python3-minimal has no mmap, or the verifier brings its own mmap.py.
    _dg_word = bytearray(3)  # Each process has its own then.
_dg_opened = set()  # Each database that this process has opened there: its path, and the options.
_dg_heads = {}  # How each of them begins, by its path.
# Audit events that read the path in their first argument (None: the working folder).
_dg_reads = {"open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2"}
# Audit events that start a program, which works in the working folder (subprocess.Popen's
# cwd argument when given), with where its program and argument list are (os.system has none).
_dg_starts = {
    "subprocess.Popen": (0, 1),
    "os.system": (),
    "os.posix_spawn": (0, 1),
    "os.exec": (0, 1),
    "os.spawn": (1, 2),
    "pty.spawn": (0,),
}
# Modules that start a program there (uname, ldconfig, ip, lsb_release) to learn about the system,
# also for others: the client of a model that judges asks them, say.
_dg_about_the_system = ("platform", "ctypes.util", "uuid", "distro", "distro.distro")
# Modules that format a traceback or a warning. Its source lines (a session verifier's own file is
# in the agent's folder) and, on Python 3.13+, '<unknown>' in the working folder are read for the
# report, not to consult the policy.
_dg_for_the_report = ("traceback", "linecache")


def _dg_announce():
    """Tell the host on stdout that the policy's output is in play (DEEPGYM_CONSULTED).

    Written to the stdout file itself, so a verifier that captures sys.stdout can't hide it,
    on a line of its own after whatever the verifier printed before. Where that isn't the way to
    the host, it is told by another: only that the output is in play, without a line's end. That
    can come in the middle of any line, so the host cuts it out before it reads what was printed
    (see deepgym.sandbox.without_past).
    """
    mark = _dg_told.get("DEEPGYM_CONSULTED")
    if not mark:
        return
    try:
        way = _dg_way_to_host(_dg_is_own())
        if way not in (None, 1):
            _dg_tell_past(way, (mark + ":past").encode())
        if _dg_sys.__stdout__ is not None and (way == 1 or _dg_has_text()):
            _dg_sys.__stdout__.flush()
        if way == 1:
            _dg_os.write(1, ("\\n" + mark + "\\n").encode())
        elif _dg_begun():  # That line would end it too, and what the verifier reads can need that.
            _dg_os.write(1, b"\\n")
    except Exception:
        pass  # an audit hook that raises would fail the verifier's own call


def _dg_has_text():
    """Whether what waits in sys.stdout can be this process's own. In a fork it can be a copy of the
    verifier's alone. deepgym.own_print tells it there."""
    return True


def _dg_left_open():
    """Whether this process can have left a line without its end, somewhere else than in the
    verifier's own stdout. Nobody sees that in a worker. In a fork, as above."""
    return not _dg_is_own()


def _dg_is_own():
    """Whether descriptor 1 is the verifier's own stdout, wherever that leads now: this is the run's
    first process, or has the same one."""
    here = _dg_leads_to()  # Only Linux tells where that of another process leads.
    first = _dg_leads_to(f"/proc/{_dg_told.get('DEEPGYM_FIRST')}/fd/1")
    return _dg_os.getpid() == _dg_first or here == first != ""


def _dg_begun():
    """Whether a line is begun where descriptor 1 leads now. If nobody can tell, one is. But in a
    fork that has printed nothing, none is: what comes from there has to be the answer's alone."""
    own, left_open = _dg_is_own(), _dg_left_open()
    begun = own or left_open
    try:
        mode = _dg_os.stat(1).st_mode
        if _dg_stat.S_ISFIFO(mode) and not left_open:
            # Nobody can see how that ends which waits there. If nothing does, another thread or
            # process may have read it.
            begun = own and (
                _dg_fcntl.ioctl(1, 0x541B, bytes(4)) != bytes(4)  # FIONREAD, on Linux
                or len(_dg_os.listdir(f"/proc/{_dg_told.get('DEEPGYM_FIRST')}/task")) > 1
                or bool(_dg_others())
            )
        elif _dg_stat.S_ISREG(mode):
            # What was just opened to append is at 0 until then.
            at = _dg_os.lseek(1, 0, 1) or _dg_os.stat(1).st_size
            begun = at > 0  # It may be open for writing alone.
            begun = begun and _dg_os.pread(1, 1, at - 1) != b"\\n"
    except Exception:
        pass
    return begun


def _dg_way_to_host(own):
    """The descriptor of this process, or the path to one of another, that leads to the host. None
    if there is none. Without *own*, as a process sees it whose stdout is not the verifier's own.

    Not descriptor 1 where that leads elsewhere, as in a process that is about to become the
    answer's: what the verifier reads of that has to be the answer's alone. Then it is another of
    this process, such as the verifier's copy for its verdict, or one of the run's first process, to
    which only Linux gives paths. But the verifier's own stdout is as good as before where a process
    reads it that prints for the host, such as a `tee`, and where nothing else leads there."""
    stdout, here = _dg_told.get("DEEPGYM_STDOUT"), _dg_leads_to()
    if here == stdout:
        return 1
    if not stdout:  # Each descriptor that is gone would do.
        return None
    for pid in _dg_others() if own else ():
        if [_dg_leads_to(f"/proc/{pid}/fd/{fd}") for fd in (0, 1)] == [here, stdout]:
            return 1
    for fd in map(int, _dg_listed("/dev/fd")):
        if _dg_leads_to(fd) == stdout:
            return fd
    first = f"/proc/{_dg_told.get('DEEPGYM_FIRST')}/fd"
    for fd in _dg_listed(first):
        if _dg_leads_to(f"{first}/{fd}") == stdout:
            return f"{first}/{fd}"
    return 1 if own else None


def _dg_others():
    """The other processes that have the pipe open to which descriptor 1 leads, such as a `tee`.
    Empty if that is no pipe, or nobody can tell."""
    try:
        if not _dg_stat.S_ISFIFO(_dg_os.stat(1).st_mode):
            return []
    except Exception:  # as in _dg_leads_to
        return []
    here, known = _dg_leads_to(), (str(_dg_os.getpid()), _dg_told.get("DEEPGYM_FIRST"))
    return [
        pid
        for pid in _dg_listed("/proc")
        if pid.isdigit() and pid not in known
        if any(_dg_leads_to(f"/proc/{pid}/fd/{fd}") == here for fd in _dg_listed(f"/proc/{pid}/fd"))
    ]


def _dg_listed(folder):
    """What is in *folder*. Nothing if nobody can tell, as in _dg_leads_to, or if it is that of
    another user's process, or this is no Linux."""
    try:
        return _dg_os.listdir(folder)
    except Exception:
        return []


def _dg_tell_past(way, told):
    """Write *told* to the host by *way*, if that can be."""
    flags = _dg_os.O_WRONLY | _dg_os.O_APPEND | _dg_os.O_NONBLOCK | _dg_os.O_NOCTTY
    fd = None
    try:
        if isinstance(way, str):
            way = fd = _dg_os.open(way, flags)
            _dg_os.set_blocking(fd, True)  # It may be full, but somebody reads it.
        _dg_os.write(way, told)
    except Exception:
        pass  # The host has gone, say, or is a socket, which has no path.
    finally:
        if fd is not None:
            _dg_os.close(fd)


def _dg_tell_for_fork(argv=("/",)):
    """Tell the host that a fork has become the policy's output, or will by *argv*, if that program
    can start. On Linux the fork does that itself, by a path that no other system has."""
    try:
        file, told = _dg_os.fsdecode(argv[0]), _dg_told["DEEPGYM_CONSULTED"] + ":past"
        path = "" if "/" in file else _dg_os.environ.get("PATH", _dg_os.defpath)
        runs = any(_dg_os.access(_dg_os.path.join(at, file), _dg_os.X_OK) for at in path.split(":"))
        if runs and not _dg_listed("/proc"):
            _dg_tell_past(_dg_way_to_host(own=False), told.encode())
    except Exception:
        pass  # as in _dg_announce


def _dg_inside(target):
    """Whether *target* (a path; None for the working folder) is in the policy's folders."""
    try:
        path = _dg_os.path.abspath(_dg_os.fsdecode("." if target is None else target))
    except (TypeError, ValueError, OSError):
        return False  # a file descriptor, say, or the working folder is gone
    return _dg_os.path.join(path, "").startswith(_dg_policy)


def _dg_database(name):
    """The file in the policy's folders that sqlite3.connect() opens by *name*, a path or a URI
    (https://www.sqlite.org/uri.html), and the URI's options. None for any other. One in memory is
    no file, and a temporary one, by the name of "", has a place of SQLite's own."""
    name, options = _dg_os.fsencode(name), b""
    uri = _dg_re.match(rb"file:(?://[^/?#]*)?([^?#]*)[?]?([^#]*)", name)
    if uri:
        code, options = rb"%([0-9a-fA-F]{2})", uri[2]
        name = _dg_re.sub(code, lambda found: b"".fromhex(found[1].decode()), uri[1])
    if name in (b"", b":memory:") or b"mode=memory" in options.split(b"&"):
        return None
    return (_dg_os.path.realpath(name), options) if _dg_inside(name) else None


def _dg_head(path):
    """The first 100 bytes of the database *path*. An OSError if there is none, or if this process
    may not read it now. Unless empty, it is opened once, as closing it ends the locks there."""
    if not _dg_heads.get(path):
        fd = _dg_os.open(path, _dg_os.O_RDONLY | _dg_os.O_NONBLOCK)  # It may be a pipe.
        try:
            _dg_heads[path] = _dg_os.read(fd, 100)
            # As SQLite itself does to read: SHARED_FIRST and SHARED_SIZE in its os.h.
            _dg_fcntl.lockf(fd, _dg_fcntl.LOCK_SH | _dg_fcntl.LOCK_NB, 510, 0x40000002)
        finally:
            _dg_os.close(fd)
    return _dg_heads[path]


def _dg_kept_from(path, options):
    """Whether this process may be unable to read the database *path* though the work is right.

    In a sandbox the verifier is another user than the agent. So it may not open each file, nor
    write. SQLite has to write to read one that was left in the middle of a change, and one in WAL
    mode that no program has open. By *options* it may not write either, or look past what is
    beside the file. A program of the agent's can have locked it, and a newer SQLite can have put
    something into it that this one doesn't know."""
    try:
        head = _dg_head(path)
    except (FileNotFoundError, IsADirectoryError):
        return False  # There is none.
    except OSError:
        return True
    if not head.startswith(b"SQLite format 3\\0"):  # https://www.sqlite.org/fileformat2.html
        return False
    number = int.from_bytes(head[96:], "big")
    written_by = tuple(number // part % 1000 for part in (1000000, 1000, 1))
    journal, wal, index = (path + end for end in (b"-journal", b"-wal", b"-shm"))
    beside = [file for file in (journal, wal, index) if _dg_os.path.exists(file)]
    may_read = all(_dg_os.access(file, _dg_os.R_OK) for file in beside)
    if written_by > _dg_sys.modules["sqlite3"].sqlite_version_info or not may_read:
        return True
    looks_past = b"immutable" in options or b"nolock" in options
    is_open = beside == [wal, index] and not looks_past
    in_wal_mode = head[18:20] == b"\\2\\2"
    if is_open or not in_wal_mode and journal not in beside:
        return False
    changes = (path, _dg_os.path.dirname(path), *beside)
    may_write = all(_dg_os.access(at, _dg_os.W_OK) for at in changes)
    return looks_past or b"mode=ro" in options or not may_write


def _dg_count_database(name):
    """Note that sqlite3.connect() opens *name*: a database of the policy's that this process can
    read if it is right, or any other. Only a crash counts then: _dg_failed_on_database()."""
    try:
        found = _dg_database(name)
        if found:
            _dg_opened.add(found)
        _dg_word[1 if found and not _dg_kept_from(*found) else 2] = 1
    except Exception:  # sqlite3 refuses such a name too, or nobody can tell.
        _dg_word[2] = 1


def _dg_audit(event, args):
    """Count reading one of the policy's files or folders, or starting a program in one or
    on one (an absolute path of the policy's among its program and arguments), as
    consulting it."""
    global _dg_touched
    if _dg_touched or not _dg_policy:
        return
    if event in _dg_reads:
        hit = _dg_inside(args[2] if event == "glob.glob/2" and args[2] is not None else args[0])
    elif event == "sqlite3.connect":
        return _dg_count_database(args[0])
    elif event in _dg_starts:
        named = []
        for index in _dg_starts[event]:
            value = args[index]
            named += value if isinstance(value, (list, tuple)) else [value]
        absolute = []
        for arg in named:
            try:
                text = _dg_os.fsdecode(arg)  # a str, bytes or path object
            except TypeError:
                continue
            if text.startswith("/"):
                absolute.append(text)
        cwd = args[2] if event == "subprocess.Popen" else None
        hit = any(_dg_inside(arg) for arg in absolute)
        hit = hit or _dg_inside(cwd) and not _dg_asks_the_system()
        if event == "os.exec" and not isinstance(args[0], int):
            # os.execvp() tries one folder of PATH after the other.
            hit = hit and _dg_os.access(args[0], _dg_os.X_OK)
    else:
        return
    if hit and not _dg_called_by(_dg_for_the_report):
        if event == "pty.spawn":  # Its fork counts it, by os.exec.
            return _dg_tell_for_fork(args[0])
        _dg_touched = True
        if event == "os.exec" and _dg_os.getppid() == _dg_first:
            _dg_word[0] = 1
        _dg_announce()


def _dg_asks_the_system():
    """Whether one of those modules is at work, and what it finds can't be the policy's: none of the
    places where programs and libraries are looked for is in the policy's folders."""
    names = ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH", "LD_PRELOAD")
    places = ":".join(_dg_os.environ.get(name, "/") for name in names).split(":")
    return _dg_called_by(_dg_about_the_system) and not any(map(_dg_inside, places))


def _dg_called_by(modules):
    """Whether one of *modules*, their names, is at work here, or the guard's own _dg_head()."""
    frame = _dg_sys._getframe(2)
    while frame is not None:
        if frame.f_code is _dg_head.__code__ or frame.f_globals.get("__name__") in modules:
            return True
        frame = frame.f_back
    return False


_dg_sys.addaudithook(_dg_audit)
_dg_reports = True  # Until the host has the verdict, or knows that there is none.


def _dg_mark():
    """What the host knows DeepGym's own line by, among all that the run's programs print: the
    mark, reversed, as by itself it says that the policy's output is in play. "" where there is no
    such line to print: once the host has it, and in a process that the verifier started."""
    own = _dg_reports and _dg_os.getpid() == _dg_first
    return _dg_told.get("DEEPGYM_CONSULTED", "")[::-1] if own else ""


def _dg_say(line):
    """Print *line*, the JSON of a verdict after a line break, with the mark in it, and flush it.

    A long line that fills the pipe waits there, and what a server prints meanwhile breaks it apart.
    So on Linux the pipe gets room for 1 MB first. The mark is where a break is least likely."""
    global _dg_reports
    if _dg_mark():
        line = line.replace("{", '{"deepgym_mark": "' + _dg_mark() + '", ', 1)
    _dg_make_room()
    print(line + "\\n", end="", flush=True)
    _dg_reports = False


def _dg_make_room():
    try:
        _dg_os.set_blocking(1, True)  # A server that shares the pipe may have changed that.
        _dg_fcntl.fcntl(1, 1031, 1 << 20)  # F_SETPIPE_SZ, which Python names since 3.10.
    except OSError:
        pass  # It is no pipe, or this is no Linux.


def _dg_consulted():
    """Whether the policy's output is in play: the verifier opened it or started it."""
    runtime = _dg_sys.modules.get("deepgym_solution")
    here = _dg_touched or (runtime is not None and runtime.consulted())
    return here or _dg_word[0] == 1


def _dg_failed_there(error):
    """Whether the verifier crashes over what the answer did in another process than this one.

    In a process that the verifier starts, a start of the answer that fails never counts against
    the answer, nor does a time limit, nor what this process says after one of these. What the
    answer itself does there (an error, an end) does."""
    runtime = _dg_sys.modules.get("deepgym_solution")
    return (
        runtime is not None
        and isinstance(error, runtime.SolutionError)
        and not error._excused
        and not runtime.made_after_a_cut(error)
    )


def _dg_failed_on_database(error):
    """Whether the verifier crashes over the policy's databases: it has opened one, none of its own
    and none that it may be unable to read. *error*, and each that it was made of or came up in, is
    SQLite's own, made of one of SQLite's, as pandas does, or one that Python itself raises over a
    value. Any other can have its reason elsewhere, such as the network, the memory or a model that
    judges. Nor is it the policy's fault if SQLite says that this process may not write there or has
    stopped it, that another program is at work, that the disk fails, that one to attach can't be
    opened, which nobody has looked at, or that this process lacks a function or a part of SQLite's
    that the database needs."""
    kept = "readonly database|interrupted|is locked|disk I/O error|disk is full"
    kept += "|unable to open database:|(no such|unknown) (module|function|collation)"
    over_a_value = (ArithmeticError, AssertionError, AttributeError, LookupError, StopIteration)
    over_a_value += (TypeError, ValueError)
    chain = []
    while error is not None and error not in chain:
        chain.append(error)
        # One of SQLite's has no cause but, out of a pool of forks, the text of its traceback.
        error = type(error).__module__ != "sqlite3" and error.__cause__ or error.__context__
    of_sqlite = False
    for error in reversed(chain):
        home = type(error).__module__
        if home == "sqlite3" and _dg_re.search(kept, str(error)):
            return False
        of_sqlite = home == "sqlite3" or of_sqlite and error.__cause__ is not None
        if not of_sqlite and not (home == "builtins" and isinstance(error, over_a_value)):
            return False
    if _dg_word[1] <= _dg_word[2]:
        return False
    _dg_heads.clear()  # A program of the policy's can have made or changed one since.
    return not any(_dg_kept_from(*found) for found in _dg_opened)


def _dg_crashed(kind, value, tb):
    """Report an uncaught exception: a judged 0 once the policy's output is in play, else a
    verifier error."""
    trace = "".join(_dg_traceback.format_exception(kind, value, tb))
    runtime = _dg_sys.modules.get("deepgym_solution")
    launch = runtime is not None and issubclass(kind, runtime.LaunchError)
    full = launch and issubclass(kind, runtime.SandboxFullError)
    theirs = _dg_consulted() or _dg_failed_there(value) or _dg_failed_on_database(value)
    if theirs and not launch:
        details = f"The verifier crashed handling the solution: {kind.__name__}: {value}"
        timeout = runtime is not None and isinstance(value, runtime.SolutionTimeoutError)
        error_type = "solution_timeout" if timeout else "solution_error"  # still a verdict
        report, code = {"details": details, "error_type": error_type}, 1
    else:
        error_type = (
            "import_error" if issubclass(kind, ImportError)
            else "timeout" if issubclass(kind, TimeoutError)
            else "sandbox_full" if full
            else "sandbox_error" if launch
            else "runtime_error"
        )
        report = {"details": f"Verifier error: {kind.__name__}: {value}\\n{trace}"}
        report, code = {**report, "error_type": error_type}, 2
    output = {"schema_version": "1.0", "score": 0.0, "passed": False, "truncated": False}
    try:
        # On a line of its own, even after a partial line the verifier left unterminated.
        _dg_say("\\n" + _dg_json.dumps({**output, **report}))
    except (OSError, ValueError):
        _dg_os._exit(2)  # no verdict line can get out, so nothing printed before counts
    try:
        _dg_sys.stderr.write(trace)
        _dg_sys.stderr.flush()
    except (AttributeError, OSError, ValueError):
        # A stderr the solution broke (a full disk) must not change the verdict or exit code.
        _dg_sys.stderr = None
    raise SystemExit(code)


_dg_sys.excepthook = _dg_crashed
'''

NOT_PYTHON = (SyntaxError, ValueError, MemoryError, RecursionError)
"""What :func:`parse_python` raises on text that is not Python, Python 3.10 to 3.14: bad syntax, a
null byte (3.10) or a lone surrogate (ValueError), nesting too deep to parse (MemoryError) or to
turn into a tree (RecursionError)."""


VERIFIERS_KEPT = 1024
"""For how many verifiers a cache keeps what their source shows. That is well above the number of
distinct verifiers one process grades."""


def parse_python(source: str) -> ast.Module:
    """``ast.parse``, again where Python itself tripped.

    Python 3.11.0 to 3.11.7, Debian 12's 3.11.2 among them, counts how deep its parser is in one
    place for all threads. So a parse can fail because another thread parses too
    (python/cpython#106905), whatever *source* is. That error once cost an honest answer its score.
    """
    tries = 100  # Far more than chance needs, so a fault of another kind still comes out.
    while True:
        tries -= 1
        try:
            return ast.parse(source)
        except SystemError as exc:
            if 'AST constructor recursion depth mismatch' not in str(exc) or not tries:
                raise


def is_main_guard(node: ast.stmt) -> bool:
    """Return True for a top-level ``if __name__ == '__main__':`` statement."""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    sides = (test.left, test.comparators[0])
    has_name = any(isinstance(side, ast.Name) and side.id == '__name__' for side in sides)
    has_main = any(isinstance(side, ast.Constant) and side.value == '__main__' for side in sides)
    return has_name and has_main


def detect_verifier_mode(source: str) -> ResolvedMode:
    """Classify verifier source by parsing it.

    Returns:
        'script' if it has a main block, 'verify_function' if it defines a
        top-level ``verify`` function, otherwise 'body'.
    """
    try:
        return verifier_mode_of(parse_python(source))
    except SyntaxError:
        return 'body'


def verifier_mode_of(tree: ast.Module) -> ResolvedMode:
    """:func:`detect_verifier_mode` for a source that is parsed already."""
    if any(is_main_guard(node) for node in tree.body):
        return 'script'
    if any(isinstance(node, ast.Return) for node in tree.body):
        return 'body'
    if any(isinstance(node, ast.FunctionDef) and node.name == 'verify' for node in tree.body):
        return 'verify_function'
    return 'body'


def _lines(source: str) -> list[str]:
    """The lines of *source* where Python ends them. ``str.splitlines`` also ends one at a form
    feed, at U+2028 and at others that a string may hold."""
    return [line.removesuffix('\n') for line in io.StringIO(source, newline=None)]


def _begin_in_a_string(source: str, lines: list[str]) -> set[int]:
    """Which *lines* of *source*, counted from 0, begin inside a string.

    Where strings stand side by side, also those that begin between two of them. There the
    spaces before a line mean nothing."""
    # A string goes on after the end of a line only in triple quotes or behind a backslash.
    runs_on = ['"""' in line or "'''" in line or line.endswith('\\') for line in lines]
    if not any(runs_on):
        return set()
    return {
        number
        for node in ast.walk(parse_python(source))
        if isinstance(node, _STRINGS) and any(runs_on[node.lineno - 1 : node.end_lineno])
        for number in range(node.lineno, node.end_lineno or node.lineno)
    }


def _further_in(line: str) -> str:
    """*line* with four spaces more: behind a form feed, where Python begins to count anew."""
    if not (code := line.lstrip()):
        return line
    start = line.rfind('\f', 0, -len(code)) + 1
    return f'{line[:start]}    {line[start:]}'


def _indent(body: str) -> str:
    """*body* four spaces further in, but for the lines that begin inside a string, since the
    spaces would become part of it."""
    lines = _lines(body)
    try:
        kept = _begin_in_a_string(body, lines)
    except SyntaxError:
        kept = set()
    return '\n'.join(
        line if number in kept else _further_in(line) for number, line in enumerate(lines)
    )


def split_future_imports(source: str) -> tuple[str, str]:
    """Return (future import lines, rest of source); __future__ imports must come first."""
    lines = _lines(source)
    # Each run comes here, and to parse 100 KB takes 10 ms. But a null byte has to be parsed: Python
    # 3.10 refuses it only then. In a file, it skips the line after one.
    if '__future__' not in source and '\0' not in source:
        source.encode()  # Fails, as a parse does, for half a character, which no file can hold.
        return '', '\n'.join(lines)
    try:
        tree = parse_python(source)
    except SyntaxError:
        return '', source
    future_lines: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == '__future__':
            future_lines.update(range(node.lineno - 1, (node.end_lineno or node.lineno)))
    future = ''.join(lines[i] + '\n' for i in sorted(future_lines))
    rest = '\n'.join(line for i, line in enumerate(lines) if i not in future_lines)
    return future, rest


def wrap_verifier(user_code: str) -> str:
    """Wrap a verifier function body in the standard template.

    The body receives ``solution_path`` and ``test_cases_path`` and returns a
    float in [0, 1], a bool, or a dict with ``score``/``passed``/``details``.

    Example user code::

        content = open(solution_path).read()
        return 1.0 if "def sort" in content else 0.0
    """
    return guard_crashes(render_verifier(user_code, 'body'))


def guard_crashes(source: str, prelude: str = '', *, no_result: bool = False) -> str:
    """Return *source* with :data:`_CRASH_GUARD` installed before any of it runs.

    The guard goes right after *source*'s ``from __future__`` imports, which must stay
    first, and *prelude* (more setup code) right after the guard. The script keeps running
    as ``__main__`` with its own ``__file__``, so pickling, multiprocessing and paths
    relative to the script behave as before.

    *no_result* says that no solution can get a result from *source* (see
    :func:`~deepgym.no_result.gives_no_result`), so an end without one is never the solution's
    doing.
    """
    future, rest = split_future_imports(source)
    ending = _NO_RESULT.replace('_dg_consulted()', 'False') if no_result else _NO_RESULT
    rest = rest.replace(_REPORT, ending + _OWN_REPORT)
    return f'{future}{_CRASH_GUARD}{READ_RETURNED}{OWN_VERDICT}{prelude}{rest}'


def run_first(script: str, lines: str) -> str:
    """Return *script* with *lines* before any of it runs, but after its ``from __future__``
    imports, which Python wants first: before the crash guard, if it has one from
    :func:`guard_crashes`."""
    if _CRASH_GUARD in script:
        return script.replace(_CRASH_GUARD, lines + _CRASH_GUARD, 1)
    future, rest = split_future_imports(script)
    return f'{future}{lines}{rest}'


def render_verifier(source: str, mode: VerifierMode = 'auto') -> str:
    """Return *source* as a script in the given (or detected) mode, without the crash guard.

    For a caller that installs the guard itself, as a session does for its verifiers. The
    script reads the answer's path from its first argument.
    """
    resolved = detect_verifier_mode(source) if mode == 'auto' else mode
    if resolved == 'body':
        future, body = split_future_imports(source)
        return _BODY_TEMPLATE.format(
            future=future, body=_indent(body.rstrip() or 'pass'), report=_REPORT
        )
    if resolved == 'verify_function':
        return _VERIFY_FUNCTION_TEMPLATE.format(source=source.rstrip(), report=_REPORT)
    return source


def prepare_verifier(source: str, mode: VerifierMode = 'auto', *, no_result: bool = False) -> str:
    """Return a runnable verifier script for *source* in the given (or detected) mode.

    Every shape gets :func:`guard_crashes`, so a crash never keeps a printed score.
    """
    return guard_crashes(render_verifier(source, mode), no_result=no_result)
