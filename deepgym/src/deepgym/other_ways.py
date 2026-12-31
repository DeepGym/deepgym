"""The lines that notice by which other ways a verdict can reach the host than the verifier's own
print().

Those of :mod:`deepgym.own_print` see what is printed to the verifier's sys.stdout. A verdict can
come out unseen as well: by descriptor 1, by another program, or by a print() that the answer has
replaced. After that they can't say that the verifier printed none.
"""

OTHER_WAYS = '''\
import builtins as _dg_builtins
import gc as _dg_gc

_dg_ways = []  # As _dg_way gives it at the start, and when the verifier came to the answer.
_dg_others = False  # Whether a later verdict can have come from elsewhere, but for the answer.
_dg_kept = False  # Whether the verifier holds another way to its stdout, for later too.
_dg_unsure = False  # Whether a verdict can have come out unseen. It matters if none was seen.
_dg_packed = False  # Whether a compiled package of the verifier's can have printed one so.
_dg_answers = False  # Whether the answer has printed for itself here, or started a program.
_dg_looks = True  # Until somebody else could see that these lines look, or refuse it.


@_dg_unless(False)
def _dg_is_stdout(file):
    """Whether *file*, a path or a descriptor, is what the host reads."""
    # macOS gives the first two numbers of their own.
    return file in ("/dev/stdout", "/dev/fd/1") or _dg_os.path.samestat(_dg_os.stat(file), _dg_host)


def _dg_weakly(one):
    """*one*, but held weakly. What the verifier drops has to go at that moment, as an open file
    then holds what was written, for example. What can't be held so counts as changed."""
    try:
        return _dg_ref(one)
    except TypeError:
        return None if one is None else object()


def _dg_way(names):
    """What print() and json.dump() call for code that has these *names*."""
    write = getattr(getattr(_dg_sys, "stdout", None), "write", None)
    method = getattr(write, "__self__", write), getattr(write, "__func__", None)
    way = names.get("print"), _dg_builtins.print, _dg_json.dump, *method
    return [_dg_weakly(one) for one in way]


def _dg_stop():
    """Look no more, as an audit hook or a trace of somebody else's could see that, or refuse it.
    From now on nobody can tell who prints a verdict."""
    global _dg_looks, _dg_others, _dg_kept
    if _dg_looks:
        _dg_looks, _dg_others, _dg_kept = False, True, True
        del _DgStdout.write, _DgStdout.flush, _DgStdout.buffer


def _dg_still():
    """Whether these lines still look at what is printed."""
    if _dg_looks and (_dg_sys.gettrace() or _dg_sys.getprofile()):
        _dg_stop()
    return _dg_looks


def _dg_elsewhere(frame, kept=False):
    """Note that what the code in *frame* does can print the verifier's verdict unseen. *kept* says
    that it can do so later too.

    A verdict that was seen counts nevertheless if the answer does it, unless the verifier waits for
    that, or if the answer can have done it after the verifier's end."""
    global _dg_others, _dg_kept, _dg_unsure
    whose, _dg_unsure = _dg_whose(frame), True
    if whose == "the answer":
        _dg_others = _dg_others or _dg_waiting(frame) is not None and _dg_runs()
    elif whose == "the verifier" or _dg_runs() or not _dg_ran:
        _dg_others, _dg_kept = True, _dg_kept or kept


def _dg_prints(frame, whose):
    """Whether what the code in *frame* prints is the verifier's. Note it if that isn't certain."""
    global _dg_answers
    # While descriptor 1 leads elsewhere, nobody can tell where this ends up.
    if whose == "the verifier" and _dg_is_stdout(1):
        return True
    if whose == "the answer":
        waiting = _dg_waiting(frame)
        way = _dg_way(waiting.f_globals if waiting else _dg_names)
        # It prints for itself, but not where it stands in for Python. And after the verifier's end
        # it can print what it has kept of that.
        if way in _dg_ways and (waiting or _dg_runs()):
            _dg_answers = True
            return False
    _dg_elsewhere(frame)
    return False


# Audit events that name the program they start, with how many of their arguments do so.
_dg_named = {"subprocess.Popen": 3, "os.posix_spawn": 2, "os.exec": 2}
_dg_moving = {"os.rename", "os.link", "os.symlink"}
_dg_starting = {"os.system", "os.fork", "os.forkpty"}
_dg_watched = {*_dg_named, *_dg_moving, *_dg_starting, "open", "os.putenv"}
_dg_watched |= {"exec", "import", "ctypes.dlsym"}
_dg_watchers = {"sys.addaudithook", "sys.monitoring.register_callback"}
_dg_limits = "PyThreadState_SetAsyncExc"  # Time limits take it from ctypes. It prints nothing.


def _dg_spawns(frame):
    """Whether multiprocessing, or a package like it, starts a process without a fork now: it opens
    a pipe to it, and joblib's loky does so by os.fdopen."""
    callers = frame, frame and frame.f_back
    return any(one and ".popen_" in str(one.f_globals.get("__name__")) for one in callers)


def _dg_watch(event, args):
    """Notice what can print a verdict past the verifier's sys.stdout."""
    global _dg_seen, _dg_place, _dg_packed, _dg_answers
    if event in _dg_watchers:
        _dg_stop()
    if not _dg_looks or event not in _dg_watched:
        return
    if event == "os.putenv" and args[0] == b"DEEPGYM_CASE_TIMEOUT":
        _dg_keep_place()  # A session's first lines set this once they have named the answer.
    if _dg_names["_dg_touched"] and _dg_answer is None:
        _dg_ways.append(_dg_way(_dg_names))
        _dg_keep_answer()
    frame, opens = _dg_getframe().f_back, event == "open"
    whose = _dg_whose(frame)
    if whose == "its runtime":
        return  # That runs the answer in a process of its own, and prints nothing here.
    if event == "exec":
        if _dg_begins(args[0]) and _dg_runs():
            _dg_seen = False  # What came before can't be the last word on it.
    elif event == "ctypes.dlsym" and args[1] != _dg_limits or opens and _dg_is_stdout(args[0]):
        _dg_elsewhere(frame, kept=True)
    elif event == "import" and args[1]:  # A compiled module can print too, or start a program.
        if not _dg_is_installed(args[1]):
            _dg_elsewhere(frame)
        elif "-packages/" in args[1] and whose != "the answer":
            _dg_packed = True
    elif (
        event in _dg_named and not _dg_starts_the_answer(*args[: _dg_named[event]])
        or event in _dg_starting
        or opens and _dg_spawns(frame)
    ):
        if whose != "the answer":  # What that starts is its own.
            _dg_elsewhere(frame)
            _dg_place = ""  # That may change it.
        else:
            _dg_answers = True
    moved = event in _dg_moving
    if whose != "the answer" and (moved or opens and args[2] & 3):
        _dg_changes(args[moved])
    if event == "os.exec" and _dg_can_start(args[0]):
        _dg_end()  # Another program takes the verifier's place.


class _DgInstead:
    """*does*, in the place of *it*, a function of os. As *it*, and unlike a function, this becomes
    no method of a class that holds it, and pickle finds it by its name."""

    def __init__(self, it, does):
        self.__name__ = self.__qualname__ = it.__name__
        self.__module__, self.__doc__, self._dg_does = "os", it.__doc__, does

    def __call__(self, *args, **more):
        return self._dg_does(*args, **more)

    def __reduce__(self):
        return self.__name__


def _dg_noticed(write, data, kept=False):
    """*write*, which can print past the verifier's sys.stdout. *data* gives what, as bytes. *kept*
    is as in _dg_elsewhere."""

    def noticed(*args, **more):
        if _dg_still() and args and _dg_is_stdout(args[0]) and b"{" in data(*args[1:]):
            frame = _dg_getframe().f_back.f_back  # The one before is that of _DgInstead.
            if _dg_prints(frame, _dg_whose(frame)):
                _dg_elsewhere(frame, kept)
        return write(*args, **more)

    return _DgInstead(write, noticed)


def _dg_changed():
    """Whether print() no longer leads to where a verdict is seen, or stderr leads to stdout."""
    return _dg_way(_dg_names) not in _dg_ways or _dg_is_stdout(2)


# What Python calls the frame of code that waits for its next step.
_dg_paused = {
    _dg_types.GeneratorType: "gi_frame",
    _dg_types.CoroutineType: "cr_frame",
    _dg_types.AsyncGeneratorType: "ag_frame",
}


def _dg_left(it):
    """The code that Python can run when it takes the object *it* away: the functions of a class
    with a __del__, the rest of a generator, or what a weak reference calls."""
    if issubclass(type(it), type):
        if it is not _DgStdout and any("__del__" in vars(base) for base in it.__mro__):
            # multiprocessing.connection has a class that holds os.write. Packages that use it can
            # start processes that nobody sees here, as joblib's loky does, and those can print too.
            held = [one._dg_does if type(one) is _DgInstead else one for one in vars(it).values()]
            return [one.__code__ for one in held if type(one) is _dg_types.FunctionType]
    elif type(it) is _dg_ref:
        return [getattr(it.__callback__, "__code__", None)]
    elif type(it) in _dg_paused:
        return [getattr(getattr(it, _dg_paused[type(it)]), "f_code", None)]
    return []


def _dg_goes_on():
    """Whether code of the verifier's can run after its end, as Python takes away what is left."""
    left = [code for it in _dg_gc.get_objects() for code in _dg_left(it) if code]
    return any(_dg_author(code) in ("the verifier", "another") for code in left)


'''
