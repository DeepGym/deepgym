"""The lines that tell the verifier's own code from the answer's, where both are at work.

Those of :mod:`deepgym.own_print` ask them. Something is the answer's only if that is certain. Code
is, if it runs from the answer's whole text and nothing was added to that. A program is, if it is
the answer's file, which nobody else has changed, or a copy of it.
"""

WHOSE_CODE = '''\
import __future__ as _dg_future
import _thread as _dg_thread
import functools as _dg_functools
import re as _dg_re
import types as _dg_types
from _warnings import filters as _dg_filters
from _weakref import ref as _dg_ref

# The verifier may replace Python's functions, and so may an answer in its process. So these are
# copies, and what os.path itself calls is one too. The last has this text's name, as its errors are
# of these lines too, and of no time limit.
_dg_getframe, _dg_frames = _dg_sys._getframe, _dg_sys._current_frames
_dg_os, _dg_path = _dg_types.SimpleNamespace(**vars(_dg_os)), _dg_types.ModuleType("posixpath")
exec(_dg_os.path.__loader__.get_code("posixpath"), vars(_dg_path))
_dg_path.os, _dg_os.path = _dg_os, _dg_path
_dg_inside = _dg_types.FunctionType(_dg_inside.__code__.replace(co_filename="<deepgym>"), globals())

_dg_here = _dg_audit.__code__.co_filename
_dg_beside = _dg_os.path.join(_dg_os.path.dirname(_dg_os.path.abspath(_dg_here)), "")
_dg_library = _dg_os.path.dirname(_dg_os.__file__)
_dg_module, _dg_main = _dg_getframe(1).f_code, _dg_thread.get_ident()
_dg_place = ""  # The answer's file, if the host has named one and nobody else has changed it.
_dg_answer = None  # What it held when the verifier first came to it.
_dg_ran = False  # Whether the answer has begun to run in this process.
_dg_codes = {}  # Its code by id(), as the verifier's can be equal.
_dg_made = set()  # Files that somebody else has made, until they are looked at.
_dg_ignores = "ignore", None, Warning, None, 0  # A filter for all warnings.
_dg_most = 100
_dg_graders = _dg_os.environ.get("DEEPGYM_GRADERS") == "1"  # Whether a support file can print one.
_dg_words = b"score", b"passed"  # Those of a verdict.
# As keys, compiled code holds them whole, in quotes, or side by side as in "score passed".
_dg_key = rb"""%c%s|["']%s\\\\*["']|score\\W+passed|passed\\W+score"""
_dg_keys = [_dg_re.compile(_dg_key % (len(word), word, word)) for word in _dg_words]
_dg_errors = OSError, TypeError, ValueError, LookupError, StopIteration, SyntaxError
_dg_errors = *_dg_errors, MemoryError, RecursionError


def _dg_is_a_time_limits(error):
    """Whether *error* came from outside, for a time limit of the verifier's say. These lines call
    only Python's own code, so a signal's handler has raised it, or another thread did."""
    trace = error.__traceback__
    while trace:
        name = trace.tb_frame.f_code.co_filename
        if name != "<deepgym>" and ("-packages/" in name or not _dg_is_installed(name)):
            return True
        trace = trace.tb_next
    return isinstance(error, TimeoutError)


def _dg_unless(default):
    """Let a function return *default* where a file or a value isn't as it expects."""

    def guard(function):
        def guarded(*args):
            try:
                return function(*args)
            except _dg_errors as error:  # Its trace in a name here would keep every caller.
                if _dg_is_a_time_limits(error):
                    raise
                return default

        return guarded

    return guard


@_dg_unless("")
def _dg_real(path):
    return _dg_os.path.realpath(_dg_os.fsdecode(path))


@_dg_unless(b"")
def _dg_read(path):
    with open(path, "rb") as file:
        return file.read()


def _dg_keep_place():
    """Keep where the answer is, as the verifier may change sys.argv and its working folder."""
    global _dg_place
    _dg_place = _dg_place or _dg_real(*_dg_sys.argv[1:2])  # A session names it later.


def _dg_keep_answer():
    """Keep what the answer's file holds, before the verifier or the answer changes it."""
    global _dg_answer
    _dg_answer = b""  # This opens a file too.
    _dg_answer = _dg_read(_dg_place)  # Nothing, if the agent's work is a whole folder.


def _dg_with_functions(code):
    """*code* and that of its functions, and of theirs."""
    inner = [part for part in code.co_consts if isinstance(part, type(code))]
    return [code, *(one for part in inner for one in _dg_with_functions(part))]


@_dg_functools.lru_cache()
@_dg_unless(None)
def _dg_whole(flags):
    """The answer as code. With *flags* as exec gives it in a file that imports annotations.

    The verifier has compiled it before, and may count the warnings, or what is imported now. So
    this ignores them as warnings.catch_warnings does, but without that module."""
    filters = getattr(_dg_sys.modules.get("warnings"), "filters", _dg_filters)
    filters.insert(0, _dg_ignores)
    try:
        return compile(_dg_answer, "the answer", "exec", flags, True)
    finally:
        filters.remove(_dg_ignores)


@_dg_unless(False)
def _dg_begins(code):
    """Whether *code*, which begins to run, is the answer: all of that and no more. If so, note it
    and its functions."""
    global _dg_ran
    names = [name.encode() for name in code.co_names if name[:2] != "__"] if _dg_answer else ()
    if not (names and all(name in _dg_answer for name in names)):
        return False  # Most code is told from the answer so. To compile that can take long.
    for flags in (0, _dg_future.annotations.compiler_flag):
        if _dg_whole(flags) == code:  # They may have different file names.
            _dg_codes.update((id(one), _dg_ref(one)) for one in _dg_with_functions(code))
            _dg_ran = True
            return True
    return False


@_dg_unless(False)
def _dg_is_verifiers(name):
    """Whether the file *name* is the verifier or came with it. A copy of the answer is newer."""
    if name == _dg_here:
        return True
    beside = name.startswith(_dg_beside) and not _dg_inside(name)
    return beside and _dg_os.stat(name).st_ctime < _dg_began


def _dg_is_installed(name):
    """Whether the file *name* is Python's own or a package's."""
    return name.startswith((_dg_library, "<frozen")) or "-packages/" in name


def _dg_author(code):
    """Whose *code* is: "the verifier" (its support files too), "the answer", "its runtime"
    (deepgym_solution), "another" if that isn't certain, or "" for Python's own or a package's."""
    known = _dg_codes.get(id(code))
    if known and known() is code:
        return "the answer"
    name = code.co_filename
    if name.endswith("/deepgym_solution.py"):
        return "its runtime"
    if _dg_is_verifiers(name):
        return "the verifier"
    return "" if _dg_is_installed(name) else "another"


def _dg_whose(frame):
    """Whose code is at work in *frame*, as _dg_author gives it. It is "" where a thread, or the
    program's end, has called Python's own code."""
    whose = ""
    while frame and not whose:
        whose, frame = _dg_author(frame.f_code), frame.f_back
    return whose


def _dg_callers(frame):
    """*frame* and those that wait for it, but no more than _dg_most. An answer can call itself a
    million times and print each time, which would take for ever."""
    callers = []
    while frame and len(callers) < _dg_most:
        callers.append(frame)
        frame = frame.f_back
    return callers


def _dg_waiting(frame):
    """The frame of the verifier's code that waits for *frame*, if any does."""
    seen = ""  # The answer can be many calls deep in its file.
    for caller in _dg_callers(frame):
        name = caller.f_code.co_filename
        if name != seen and _dg_is_verifiers(name):
            return caller
        seen = name
    return None


def _dg_hold_program(callers):
    """Whether the verifier's program is among *callers*, or these are too many to tell."""
    return len(callers) == _dg_most or any(one.f_code is _dg_module for one in callers)


def _dg_runs():
    """Whether the verifier's program still runs, or only what follows its end."""
    # They hold this frame too. In a name here they would keep it, and with it every caller.
    return _dg_hold_program(_dg_callers(_dg_frames().get(_dg_main)))


def _dg_changes(path):
    """Note that somebody else than the answer changes or makes *path*. If that is the answer's file
    or a folder with it, a grader of the verifier's can be there from now on."""
    global _dg_place
    path = _dg_real(path)
    # An import keeps the compiled code of it.py in __pycache__/it.cpython-314.pyc. That of a
    # package counts, as it can be the grader that the answer's program runs.
    source = path.replace("/__pycache__/", "/").rpartition(".cpython-")[0] + ".py"
    pythons = source.startswith(_dg_real(_dg_library)) and "-packages/" not in source
    if not (pythons or source.endswith("/deepgym_solution.py") or _dg_is_a_copy(source)):
        _dg_made.add(path)
    if path and _dg_os.path.join(_dg_place, "").startswith(_dg_os.path.join(path, "")):
        _dg_place = ""


@_dg_unless(False)
def _dg_is_a_copy(path):
    """Whether the file *path* holds the whole answer, and no more."""
    alike = _dg_answer and _dg_os.stat(path).st_size == len(_dg_answer)
    return bool(alike) and _dg_read(path) == _dg_answer


@_dg_unless(False)
def _dg_grades(path):
    """Whether the file *path* can print a verdict: it holds both words of one, and is no copy of
    the answer. Many a package has them in its text, so its compiled code has to hold them as keys.
    A folder that was moved or linked can hold such a file."""
    if not _dg_os.path.isfile(path):  # To open a pipe can take for ever.
        return _dg_os.path.isdir(path)
    words, end = set(_dg_words), b""
    with open(path, "rb") as file:
        while words and (part := file.read(1 << 20)):
            words = {word for word in words if word not in end + part}
            end = part[-5:]
    if words or _dg_is_a_copy(path):
        return False
    if "-packages/" in path and path.endswith(".pyc"):
        code = _dg_read(path)
        return all(key.search(code) for key in _dg_keys)
    return True


def _dg_brings_a_grader():
    """Whether the verifier has a support file, or has made a file, that can print a verdict. The
    answer's program can run it, as a module for example."""
    for path in list(_dg_made):
        if _dg_grades(path):
            return True
        _dg_made.discard(path)
    return _dg_graders


@_dg_unless(False)
def _dg_starts_the_answer(program, words, folder=None):
    """Whether *program* is the answer or a copy of it, or runs one, and nothing else in there can
    print a verdict. False if that isn't certain, as for a shell's line."""
    name = _dg_os.path.basename(_dg_os.fsdecode(program)).rstrip(".0123456789")
    flags = ("-u", "-B", "-I", "-E", "-s") if name in ("python", "pypy") else ()
    if flags or name in ("node", "ruby", "perl", "bash", "sh"):
        program = next(word for word in words[1:] if word not in flags)
    path = _dg_os.path.join(_dg_os.fsdecode(folder or ""), _dg_os.fsdecode(program))
    answers = _dg_place and _dg_real(path) == _dg_place or _dg_is_a_copy(path)
    return bool(answers) and not _dg_brings_a_grader()


@_dg_unless(True)  # It can't be read, or is a descriptor.
def _dg_can_start(program):
    """Whether os.exec can start *program*. If not, the verifier goes on, as os.execvp does with the
    next folder of PATH."""
    if not _dg_os.access(program, _dg_os.X_OK) or _dg_os.path.isdir(program):
        return False
    with open(program, "rb") as file:
        head = file.read(999)
    if head.startswith(b"#!"):
        return _dg_os.access(head[2:].split()[0], _dg_os.X_OK)
    return b"\\0" in head  # as every binary has it
'''
