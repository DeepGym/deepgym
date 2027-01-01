"""The lines by which a verifier's run tells the host which verdict the verifier itself printed.

A script prints its verdict, and a function or a body may do so and end. The answer prints to the
same place. So these lines, which follow the crash guard of :mod:`deepgym.verifier_template`, look
at what the verifier's own code prints. When it ends, they print its verdict once more, with the
run's mark, for :func:`deepgym.sandbox.own_verdict`. They have names of their own, as a verifier may
use one of Python's for something else, such as ``id = 5``.

If it printed none, there is no verdict, whatever the answer printed. But that has to be certain.
The verifier may have started another program, or an answer in its own process may have replaced
sys.stdout. Then the last line of JSON counts, and the run's stderr says that DeepGym can't tell
whether it is the answer's.
"""

from deepgym.other_ways import OTHER_WAYS
from deepgym.quiet_packages import QUIET_PACKAGES
from deepgym.whose_code import WHOSE_CODE

_LOOK = '''\
import io as _dg_io
import os as _dg_shared_os
import posix as _dg_posix

import _posixsubprocess as _dg_processes

_dg_at_exit = _dg_atexit.register  # The verifier may replace it.
_dg_parts = {}  # What the verifier printed in each thread since its last whole line there.
_dg_breaks = 0  # How often somebody else can have ended a line that was begun before.
_dg_last = {}  # That number when each thread printed last.
_dg_printer = None  # The thread that printed last.
_dg_waits = 0  # How many bytes wait in sys.stdout now, at most.
_dg_open = None  # Who left the last line without an end: a thread of the verifier's, or 0.
_dg_own = ""  # The last line of JSON that the verifier itself printed.
_dg_seen = False  # Whether that is a verdict, and the answer has not begun to run here since then.
_dg_over = False  # Whether the verifier's program has ended, but for what runs at exit.


class _DgStdout(_dg_io.TextIOWrapper):
    """The verifier's sys.stdout."""

    mode = "w"

    def write(self, text):
        global _dg_breaks, _dg_printer, _dg_waits, _dg_open
        if not (text and _dg_still()):
            return super().write(text)
        told = _dg_told.get("DEEPGYM_CONSULTED", "\\0")  # The host cuts out what says that.
        if told in text:  # Not where an answer has said it: what is left could be a verdict.
            text = text.replace(told, told.upper())
        frame, thread = _dg_getframe().f_back, _dg_thread.get_ident()
        whose = _dg_whose(frame)
        own = _dg_prints(frame, whose) if "{" in text else whose != "the answer"
        begun, _dg_open = _dg_open, thread if own else 0  # A time limit can come at any moment.
        if thread != _dg_printer:  # This text can end the line of another.
            _dg_printer, _dg_breaks = thread, _dg_breaks + 1
        count = super().write(text)
        if text[-1:].splitlines() == [""]:
            _dg_open = None
        size = len(text.encode(self.encoding, self.errors))
        parts = _dg_parts.setdefault(thread, [])
        if own or parts:
            if parts and _dg_last[thread] != _dg_breaks:
                parts.append("\\0")
            _dg_last[thread] = _dg_breaks
            if begun not in (None, thread):
                parts.append("\\1")
            if not own:  # The answer's text is no part of a line of the verifier's, but can end it.
                text = "\\1" if text.splitlines() == [text] else "\\1\\n"
            parts.append(text)
            if "\\n" in text:
                _dg_look(parts)
        _dg_waits += size
        # Python holds back less than 8192 bytes. Once a line is out, another program can end it.
        if self.write_through or self.line_buffering or _dg_waits >= 8192:
            _dg_breaks += 1
        return count

    def flush(self):
        global _dg_breaks, _dg_waits
        if _dg_still():
            _dg_breaks, _dg_waits = _dg_breaks + 1, 0
        super().flush()

    @property
    def buffer(self):
        global _dg_printer
        if _dg_still():
            _dg_elsewhere(_dg_getframe().f_back, kept=True)
            _dg_printer = _dg_printer or 0  # Somebody, as nobody sees who prints by it.
        return super().buffer

    def detach(self):
        if _dg_still():
            _dg_elsewhere(_dg_getframe().f_back)
        return super().detach()


def _dg_is_forked():
    """Let the crash guard know what this fork prints itself. At first, what waits is a copy."""
    global _dg_printer, _dg_open
    _dg_printer = _dg_open = None
    _dg_names["_dg_has_text"] = lambda: _dg_printer is not None or not _dg_looks
    _dg_names["_dg_left_open"] = lambda: _dg_open is not None or not _dg_looks


def _dg_judges(line):
    return '"score"' in line and '"passed"' in line


@_dg_unless(False)
def _dg_is_json(line):
    return bool(_dg_json.loads(line))


def _dg_look(parts):
    """Find the last line of JSON among the lines of *parts*, one thread's, that are whole."""
    global _dg_own, _dg_seen, _dg_others
    lines, _, rest = "".join(parts).rpartition("\\n")
    parts[:] = [rest] if rest else []
    for sent in lines.splitlines():
        line = sent.replace("\\0", "").replace("\\1", "").strip()
        judges, alone = _dg_judges(line), line == sent.strip()
        if line.startswith("{") and line.endswith("}") and (judges or alone):
            _dg_own, _dg_seen = line, judges
            if judges:
                _dg_others = _dg_kept
                _dg_at_exit(_dg_over_now)  # It runs before all that is registered by now.
        elif not alone and (judges or line.startswith("{")):
            # Somebody else has printed on this line too, so only the host can tell what it says.
            _dg_others = _dg_others or (_dg_own not in line if _dg_seen else "\\0" in sent)


def _dg_over_now():
    """Note, when the verifier's program ends, whether a verdict that came after the one seen last
    can have come out unseen. What the answer changes later, at exit, can't hide one."""
    global _dg_others, _dg_over
    if not _dg_over:
        _dg_over, _dg_others = True, _dg_others or _dg_changed()


def _dg_flush():
    """Print what waits in sys.stdout, and in the verifier's own if that is another file. But not if
    that one leads there too: it has printed first what is newer, and at its end Python loses what
    is older, as it closes both with that file."""
    for stdout in (getattr(_dg_sys, "stdout", None), _dg_stdout):
        try:
            stdout.flush()
            if stdout is not _dg_stdout and _dg_is_stdout(stdout.fileno()):
                return
        except (AttributeError, OSError, ValueError):
            pass  # There is none, or it is closed.


def _dg_end(at_exit=False):
    """Print the verifier's own verdict once more with the mark, or that it has none. The mark by
    itself says that it can come from elsewhere, so the last line of JSON counts.

    What the verifier has not flushed yet comes first *at_exit*. Elsewhere it is lost, as ever."""
    global _dg_seen, _dg_others
    mark, _dg_names["_dg_reports"] = _dg_mark(), False
    if not mark:
        return
    if _dg_word[0]:  # By a fork, which can have had no way to the host.
        _dg_tell_for_fork()
    if at_exit:
        _dg_gc.collect()  # Python does so next, and what it takes away can print one.
        _dg_flush()
    else:
        _dg_over_now()
    for thread, parts in list(_dg_parts.items()):
        parts.append("\\n" if thread == _dg_printer else "\\0\\n")
        _dg_look(parts)
    if _dg_seen and not _dg_is_json(_dg_own):  # As above, after text that begins with "{".
        _dg_seen, _dg_others = False, True
    others = _dg_others or not _dg_seen and (
        _dg_unsure
        or _dg_packed and not _dg_answers
        or _dg_changed()
        or at_exit and _dg_goes_on()
    )
    said = '{"deepgym_mark": "' + mark + '", ' + (_dg_own[1:] or '"verdict": null}')
    rest = ("\\n" + (mark if others else said) + "\\n").encode("utf-8", "replace")
    _dg_make_room()
    try:
        while rest:  # A signal may interrupt it.
            rest = rest[_dg_os.write(1, rest) :]
    except OSError as error:
        if error.errno != 9:  # The verifier closed it, which is no reason to fail.
            _dg_os._exit(2)  # as in _dg_crashed
    if not _dg_seen and (others or not _dg_judges(_dg_own)):
        try:
            _dg_os.write(2, _dg_note if others else _dg_none)
        except OSError:
            pass  # The disk is full, or the verifier closed it. The verdict is out.


def _dg_end_at_exit():
    """Python calls this last. It closes sys.stdout later, and what is printed until then comes out,
    but only if nothing here keeps that."""
    global _dg_stdout
    _dg_end(at_exit=True)
    _dg_stop()
    _dg_stdout = None


def _dg_exit(status):
    _dg_end()
    _dg_os._exit(status)


_dg_line = (
    b"on one line, to Python's own sys.stdout: "
    b'print(json.dumps({"score": 1.0, "passed": True}))\\n'
)
_dg_note = (
    b"DeepGym did not see the verifier itself print a verdict. One in its output counts, but it "
    b"can be the answer's. Let the verifier run the answer in a process of its own, and print its "
    b"verdict last, " + _dg_line
)
_dg_none = (
    b"DeepGym did not see the verifier itself print a verdict, so there is none. A function has to "
    b"return its result. A script has to print a verdict for every answer, " + _dg_line
)
# An image's Python can begin with a sys.stdout of its own. Then the last line of JSON counts.
if _dg_first and type(_dg_sys.stdout) is _dg_io.TextIOWrapper:
    _dg_keep_place()
    _dg_host, _dg_was = _dg_os.fstat(1), _dg_sys.stdout
    _dg_how = _dg_was.encoding, _dg_was.errors, "\\n", _dg_was.line_buffering, _dg_was.write_through
    _dg_stdout = _dg_sys.stdout = _dg_sys.__stdout__ = _DgStdout(_dg_was.detach(), *_dg_how)
    del _dg_was  # It holds the file as well, which Python then closes before the last text is out.
    _dg_os.register_at_fork(after_in_child=_dg_is_forked)
    _dg_ways.append(_dg_way(_dg_names))
    _dg_sys.addaudithook(_dg_watch)
    for _dg_name, _dg_data in {
        "write": bytes,
        "writev": b"".join,
        "sendfile": lambda *_: b"{",  # The file can hold one.
        "dup2": lambda file, *_: b"{" if file == 2 else b"",  # So stderr leads there.
    }.items():
        _dg_new = _dg_noticed(getattr(_dg_os, _dg_name), _dg_data, _dg_name == "dup2")
        setattr(_dg_shared_os, _dg_name, _dg_new)
        setattr(_dg_posix, _dg_name, _dg_new)
    _dg_forks, _dg_processes.fork_exec = _dg_processes.fork_exec, _dg_fork_exec
    # The verifier ends as every program does, by os._exit, or by os.exec (see _dg_watch).
    _dg_shared_os._exit = _DgInstead(_dg_os._exit, _dg_exit)
    _dg_at_exit(_dg_end_at_exit)
'''

# Another Python than CPython, such as PyPy, can lack what these lines ask. There the last line of
# JSON counts.
OWN_VERDICT = f"""\
if _dg_sys.implementation.name == "cpython":
    exec(
        compile(r'''{WHOSE_CODE}{OTHER_WAYS}{_LOOK}''', "<deepgym>", "exec"),
        {{
            **globals(),
            "_dg_names": globals(),
            "_dg_quiet": {sorted(QUIET_PACKAGES)},
            "__builtins__": {{**vars(__import__("builtins"))}},
        }},
    )
"""
