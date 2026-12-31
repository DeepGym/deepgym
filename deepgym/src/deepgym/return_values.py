"""The lines that read what a verifier returns, for the report of :mod:`deepgym.verifier_template`,
which knows Python's own kinds only.

A verifier that works with numpy returns its numbers and bools. And what a dict says beside the
score, such as ``details`` or a case's ``id``, is there to be read, so it may be of any kind. But
only what is a number or a bool by its type gives a score. An object that the answer made is none,
whatever it says of itself.

They run before the verifier's own lines, as it may use one of Python's names for something else.
"""

_READ = '''\
def _dg_is(value, *names):
    """Whether *value* is of one of the kinds *names*, such as "numpy.bool_", by its type alone. No
    stand-in for the module has a part in that, nor has a class that only calls itself so."""
    for kind in type(value).__mro__:
        module = getattr(kind, "__module__", None)  # A class that type() makes in an exec has none.
        if f"{module}.{kind.__name__}" in names:
            return getattr(_dg_sys.modules.get(module), kind.__name__, None) is kind
    return False


def _dg_own(value):
    """*value* as Python's own bool or number, if it is one of numpy's. Else as it is."""
    if _dg_is(value, "numpy.ndarray") and value.ndim == 0:
        value = value[()]
    if _dg_is(value, "numpy.bool", "numpy.bool_"):  # numpy 2 calls it bool.
        return bool(value)
    if _dg_is(value, "numpy.floating"):
        return float(value)
    # To numpy a timedelta64 is an integer too, but it has a unit.
    if _dg_is(value, "numpy.integer") and not _dg_is(value, "numpy.timedelta64"):
        return int(value)
    return value


def _dg_plain(value):
    """*value* as JSON can hold it: what that has no kind for, such as a set or a date, as text."""
    if value is None or isinstance(value, (str, int, float)):
        return value
    if isinstance(value, dict):
        return {_dg_name(name): _dg_plain(part) for name, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [_dg_plain(part) for part in value]
    if _dg_is(value, "numpy.ndarray"):
        return _dg_plain(value.tolist())
    own = _dg_own(value)
    return own if isinstance(own, (int, float)) else _dg_text(own)


def _dg_name(name):
    """The *name* of a part, which JSON can hold only if it is no list or tuple."""
    return _dg_text(name) if isinstance(name, tuple) else _dg_plain(name)


def _dg_text(value):
    try:
        return str(value)
    except Exception:
        return object.__repr__(value)


# What has to be of its own kind, or there is no result.
_dg_strict = {"score", "passed", "truncated", "seed", "error_type", "reward_components"}
# What is only there to be read. The report takes no other names, so what is under those stays as it
# is: it can be of any kind and size.
_dg_shown = {"details", "metrics", "cases"}
# What "passed" may stand beside to give the score too: none of these can hold another one.
_dg_beside = _dg_shown | {"schema_version", "passed", "truncated", "seed", "error_type"}
# How many names of a dict without a score the output tells.
_dg_most = 20


def _dg_fields(fields):
    """The *fields* of a result, or of one of its cases, as JSON can hold them."""
    read = {}
    for name, value in fields.items():
        if name == "cases" and value is not None:
            read[name] = [_dg_fields(case) if isinstance(case, dict) else case for case in value]
        else:
            read[name] = (_dg_own if name in _dg_strict else _dg_plain)(value)
    return read


def _dg_taken(result, names):
    """What the dict *result* has under *names*, as its own ``get`` gives it."""
    absent = object()
    taken = {name: result.get(name, absent) for name in names}
    return {name: value for name, value in taken.items() if value is not absent}


def _dg_read(result):
    """What the verifier returned, for :func:`_dg_report`."""
    if _dg_is(result, "fractions.Fraction", "decimal.Decimal"):
        return float(result)
    if not isinstance(result, dict):
        return _dg_own(result)
    shown = _dg_taken(result, _dg_shown)
    try:
        _dg_json.dumps(shown)  # Most fit as they are.
    except Exception:
        shown = _dg_fields(shown)
    read = {**_dg_fields(_dg_taken(result, _dg_strict)), **shown}
    passed = read.get("passed")
    if "score" in read or passed is False or read.get("error_type") is not None:
        return read
    if passed is True and _dg_beside.issuperset(result):
        return {**read, "score": 1.0}
    names = list(result)
    more = f" and {len(names) - _dg_most:,} more" if len(names) > _dg_most else ""
    found = f'only {", ".join(map(_dg_text, names[:_dg_most]))}{more}' if names else "it is empty"
    cure = 'return "score" and "passed", with "passed" True only if the answer solves the task'
    said = f'The dict that the verifier returned has no "score", {found}; {cure}'
    if read.get("details") is not None:
        said = f'{read["details"]}\\n{said}'
    return {**read, "details": said}
'''

READ_RETURNED = f"""\
_dg_reader = {{"_dg_json": _dg_json, "_dg_sys": _dg_sys}}
_dg_reader["__builtins__"] = {{**vars(__import__("builtins"))}}
exec(compile(r'''{_READ}''', "<deepgym>", "exec"), _dg_reader)
_dg_read = _dg_reader["_dg_read"]
"""
"""Defines ``_dg_read``, which turns what the verifier returned into Python's own kinds."""
