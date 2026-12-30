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
A number passed from 0.5 on, a dict without ``passed`` with full marks only.
A return value that isn't a float, bool or dict, or a dict whose ``passed`` or
``truncated`` isn't a real bool, is a verifier error, or the solution's judged 0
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

ResolvedMode = Literal['script', 'verify_function', 'body']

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

_OWN_REPORT = _REPORT.replace('print(', '_dg_say(').replace(
    '    exit_code = 0\n    try:',
    '    if result is None:\n        _dg_no_result()\n    exit_code = 0\n    try:',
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
        "details": ("Invalid result from the solution" if by_solution else "Verifier error")
        + ": the verifier ended without a result. End it with a `return`, as in `return 1.0 if ok "
        "else 0.0`, or define `verify(solution_path)` that returns one; a verdict that it prints "
        "counts only under `if __name__ == '__main__':`.",
    }
    _dg_say("\\n" + _dg_json.dumps(output))
    # os._exit skips buffer flushing.
    _dg_sys.stdout.flush()
    _dg_os._exit(1 if by_solution else 2)


'''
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
import sys as _dg_sys
import time as _dg_time
import traceback as _dg_traceback

# The run's limit starts here. What a busy machine took to start this process is not its time. It
# is taken out, as a child that multiprocessing spawns runs these lines again: it has what is left.
_dg_first = "DEEPGYM_LIMIT" in _dg_os.environ and _dg_os.getpid()
if _dg_first:
    _dg_limit, _dg_began = float(_dg_os.environ.pop("DEEPGYM_LIMIT")), _dg_time.time()
    _dg_os.environ["DEEPGYM_BEGAN"] = str(_dg_began)
    _dg_os.environ["DEEPGYM_DEADLINE"] = str(_dg_began + _dg_limit)
    _dg_os.environ["DEEPGYM_FIRST"] = str(_dg_os.getpid())

# What this run is told, for deepgym_solution too: the verifier may clear its environment before it
# loads that.
_dg_told = {k: v for k, v in _dg_os.environ.items() if k == "PATH" or k.startswith("DEEPGYM_")}

# Each process that the verifier starts is told the same, by a note beside the run's
# deepgym_solution. It is written once, before there is any of them. The mark is not in it: it would
# be printed into what the verifier reads of that process.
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
}


def _dg_announce():
    """Tell the host on stdout that the policy's output is in play (DEEPGYM_CONSULTED).

    Written to the stdout file itself, so a verifier that captures sys.stdout can't hide it,
    on a line of its own after whatever the verifier printed before.
    """
    mark = _dg_told.get("DEEPGYM_CONSULTED")
    if mark:
        try:
            if _dg_sys.__stdout__ is not None:
                _dg_sys.__stdout__.flush()
            _dg_os.write(1, ("\\n" + mark + "\\n").encode())
        except (OSError, ValueError):
            pass  # an audit hook that raises would fail the verifier's own call


def _dg_inside(target):
    """Whether *target* (a path; None for the working folder) is in the policy's folders."""
    try:
        path = _dg_os.path.abspath(_dg_os.fsdecode("." if target is None else target))
    except (TypeError, ValueError):
        return False  # a file descriptor, say
    return _dg_os.path.join(path, "").startswith(_dg_policy)


def _dg_audit(event, args):
    """Count reading one of the policy's files or folders, or starting a program in one or
    on one (an absolute path of the policy's among its program and arguments), as
    consulting it."""
    global _dg_touched
    if event == "os.exec":
        _dg_end()  # Another program takes the verifier's place.
    if _dg_touched or not _dg_policy:
        return
    if event in _dg_reads:
        hit = _dg_inside(args[2] if event == "glob.glob/2" and args[2] is not None else args[0])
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
        hit = _dg_inside(cwd) or any(_dg_inside(arg) for arg in absolute)
    else:
        return
    if hit and not _dg_formatting_a_trace():
        _dg_touched = True
        _dg_announce()


def _dg_formatting_a_trace():
    """Whether a traceback or a warning is being formatted: its source lines (a session
    verifier's own file is in the agent's folder) and, on Python 3.13+, '<unknown>' in the
    working folder are read for the report, not to consult the policy."""
    frame = _dg_sys._getframe(2)
    while frame is not None:
        if frame.f_globals.get("__name__") in ("traceback", "linecache"):
            return True
        frame = frame.f_back
    return False


_dg_sys.addaudithook(_dg_audit)
_dg_reports = False  # True for a function and a body, until the host has their verdict or end.


def _dg_mark():
    """What the host knows DeepGym's own line by, among all that the programs of a function or a
    body print: the run's mark, reversed, as by itself it says that the policy's output is in play.
    "" where there is no such line to print: in a script, in a process that the verifier started."""
    own = _dg_reports and _dg_os.getpid() == _dg_first
    return _dg_told.get("DEEPGYM_CONSULTED", "")[::-1] if own else ""


def _dg_say(line):
    """Print *line*, the JSON of a verdict after a line break, with the mark in it, and flush it.

    A long line that fills the pipe waits there, and what a server prints meanwhile breaks it apart.
    So on Linux the pipe gets room for 1 MB first. The mark is where a break is least likely."""
    global _dg_reports
    if _dg_mark():
        line = line.replace("{", '{"deepgym_mark": "' + _dg_mark() + '", ', 1)
    try:
        _dg_fcntl.fcntl(1, 1031, 1 << 20)  # F_SETPIPE_SZ, which Python names since 3.10.
    except OSError:
        pass  # It is no pipe, or this is no Linux.
    print(line + "\\n", end="", flush=True)
    _dg_reports = False


def _dg_end(at_exit=False):
    """Tell the host that the verifier ends without a result for DeepGym's code to print. Then its
    last line of JSON is the verdict, as for a script, and no line counts for its mark.

    Written as in _dg_announce. What the verifier has not flushed yet can be the rest of a line. It
    comes first *at_exit*, where Python prints it anyway. Elsewhere it is lost, as ever."""
    global _dg_reports
    mark, _dg_reports = _dg_mark(), False
    if not mark:
        return
    if at_exit:
        try:
            _dg_sys.stdout.flush()
        except (AttributeError, OSError, ValueError):
            pass  # It has no stdout, or has closed it.
    try:
        _dg_os.write(1, ("\\n" + mark + "\\n").encode())
    except OSError:
        _dg_os._exit(2)  # as in _dg_crashed


def _dg_consulted():
    """Whether the policy's output is in play: the verifier opened it or started it."""
    runtime = _dg_sys.modules.get("deepgym_solution")
    return _dg_touched or (runtime is not None and runtime.consulted())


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


def _dg_crashed(kind, value, tb):
    """Report an uncaught exception: a judged 0 once the policy's output is in play, else a
    verifier error."""
    trace = "".join(_dg_traceback.format_exception(kind, value, tb))
    runtime = _dg_sys.modules.get("deepgym_solution")
    launch = runtime is not None and issubclass(kind, runtime.LaunchError)
    full = launch and issubclass(kind, runtime.SandboxFullError)
    if (_dg_consulted() or _dg_failed_there(value)) and not launch:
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

# Only in a function or a body. Instead of returning its result, it may print a verdict itself and
# end, in one of three ways: as every program does, by os._exit, or by os.exec (see _dg_audit).
_OWN_END = """\
_dg_reports = True
_dg_atexit.register(_dg_end, True)


def _dg_exit(status, _exit=_dg_os._exit):
    _dg_end()
    _exit(status)


_dg_os._exit = _dg_exit
"""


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
    own_end = _OWN_END if reports(source) else ''
    ending = _NO_RESULT.replace('_dg_consulted()', 'False') if no_result else _NO_RESULT
    rest = rest.replace(_REPORT, ending + _OWN_REPORT)
    return f'{future}{_CRASH_GUARD}{own_end}{prelude}{rest}'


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


def reports(script: str) -> bool:
    """Whether DeepGym's code prints the verdict of *script*, one from :func:`render_verifier` or
    :func:`guard_crashes`. It does for a function or a body, while a verifier that is a script
    prints its own."""
    return _REPORT in script or _OWN_REPORT in script


def prepare_verifier(source: str, mode: VerifierMode = 'auto', *, no_result: bool = False) -> str:
    """Return a runnable verifier script for *source* in the given (or detected) mode.

    Every shape gets :func:`guard_crashes`, so a crash never keeps a printed score.
    """
    return guard_crashes(render_verifier(source, mode), no_result=no_result)
