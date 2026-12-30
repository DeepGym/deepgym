"""Warn of a name that an environment is made with and has no field for."""

from __future__ import annotations

import difflib
import inspect
import sys
import warnings
from collections.abc import Mapping
from itertools import chain
from types import CodeType, FrameType
from typing import Any

from pydantic import BaseModel

_SAME = (
    ('env_vars', 'env'),
    ('image', 'docker_image', 'base_image', 'image_name'),
    ('max_steps', 'max_turns', 'steps'),
    ('setup_script', 'setup_command'),
    ('step_verifier_code', 'step_verifier'),
    ('timeout', 'timeout_per_step', 'step_timeout', 'per_step_timeout'),
    ('timeout', 'timeout_per_step', 'timeout_sec', 'timeout_seconds', 'verifier_timeout'),
    ('verifier_code', 'final_verifier_code', 'verifier_path', 'verifier', 'final_verifier'),
    ('verifier_code', 'final_verifier_code', 'grader', 'grader_code', 'test_code'),
)
"""Rows of names for one thing. The first in a row that a class has is the one to use there."""

_OTHERWISE = {
    'case_timeout': "Put the call into 'with case_timeout(seconds):' in the verifier.",
    'dockerfile': (
        "Build its folder with deepgym.sandboxes.build_image and give the result as 'image'."
    ),
    'setup': (
        "MultiTurnEnvironment has 'setup_script' for shell commands and 'setup_code' for Python."
    ),
}
"""What to do about a name that no single field stands for."""

_said: set[tuple[str, str, str]] = set()
"""What was warned of: a class, by its module and name, and the name it was given. Python
remembers its warnings too, but forgets them at any ``catch_warnings``."""


class WarnsOfUnknownFields(BaseModel):
    """A model that warns of a name it is called with and has no field for, once per class and
    name. pydantic ignores such a name without a word.

    It is Python's warning and not a line in the log, as it is about a line of the caller's code.
    What pydantic reads from data, as ``model_validate`` does, stays without one."""

    def __init__(self, /, **data: Any) -> None:
        __tracebackhide__ = True  # as in pydantic's own: pytest shows the call instead
        _warn_of_ignored(self, data)
        super().__init__(**data)

    # pydantic's mark of its own __init__. Without it data would go through this one too, and
    # a strict=True be lost on the way.
    __init__.__pydantic_base_init__ = True


def _warn_of_ignored(model: BaseModel, data: Mapping[str, object]) -> None:
    """Warn of each name in *data* that *model* ignores, at the line that calls its class. The
    text leaves the value out: it may be a key."""
    cls = type(model)
    names = [name for name in data if name not in cls.model_fields]
    if not names or _uses_other_names(cls):
        return
    # A dump has the computed fields too, and one that the server gives out an id.
    dumped = {'id', *cls.__pydantic_decorators__.computed_fields}
    for name in names:
        key = (cls.__module__, cls.__qualname__, name)
        if name in dumped or key in _said or (level := _level(model, name, data[name])) is None:
            continue
        text = f'{cls.__name__} has no field {name!r}, so it is ignored. {_advice(cls, name)}'
        warnings.warn(text.rstrip(), stacklevel=level)
        _said.add(key)  # last: a warning that is an error is one at the next call too


def _uses_other_names(cls: type[BaseModel]) -> bool:
    """Whether *cls* may have a use for a name that is no field: its config says what becomes of
    one, a field has an alias, or code of its own sees the names before pydantic."""
    own = cls.__pydantic_decorators__
    validators = (*own.model_validators.values(), *own.root_validators.values())
    return (
        'extra' in cls.model_config
        or any(field.validation_alias for field in cls.model_fields.values())
        or any(validator.info.mode != 'after' for validator in validators)
        or cls.__new__ is not object.__new__
    )


def _level(model: BaseModel, name: str, value: object) -> int | None:
    """The ``stacklevel`` of the line that gives *name* to the class, as the caller needs it: above
    each ``__init__`` of *model* that only hands it on. None if one of these has the name in its
    code, and so a use for it, or if pydantic gives it, from data."""
    level, frame = 2, sys._getframe(2)
    while frame and _hands_on(frame, model, name, value):
        if _mentions(frame.f_code, name):
            return None
        level, frame = level + 1, frame.f_back
    from_data = frame and frame.f_globals.get('__name__', '').startswith('pydantic.')
    return None if from_data else level


def _hands_on(frame: FrameType, model: BaseModel, name: str, value: object) -> bool:
    """Whether *frame* is a method of *model* that got *name* with this *value* in its
    ``**fields``."""
    args, _, fields, values = inspect.getargvalues(frame)
    if not (args and fields and values.get(args[0]) is model):
        return False
    got = values.get(fields)
    return isinstance(got, Mapping) and name in got and got[name] is value


def _mentions(const: object, name: str) -> bool:
    """Whether *name* stands in *const*, which is code or a constant of it."""
    if isinstance(const, CodeType):
        const = const.co_consts
    if isinstance(const, (tuple, frozenset)):
        return any(_mentions(part, name) for part in const)
    return const == name


def _advice(cls: type[BaseModel], name: str) -> str:
    """What to use in *cls* in place of *name*; empty if DeepGym has no name that is meant."""
    classes = (cls, *WarnsOfUnknownFields.__subclasses__())
    known = {*_OTHERWISE, *chain(*_SAME), *chain(*(other.model_fields for other in classes))}
    # As close as 'tool' is to 'tools'. With difflib's own cutoff 'step_timeout' is 'setup_timeout'.
    near = next(iter(difflib.get_close_matches(name, known, n=1, cutoff=8 / 9)), None)
    if near in cls.model_fields:
        return f'Did you mean {near!r}?'
    if near in _OTHERWISE:
        return _OTHERWISE[near]
    row = next((row for row in _SAME if near in row), (near,))
    for other in classes:
        for field in row:
            if field in other.model_fields:
                return f'Use {field!r}.' if other is cls else f'{other.__name__} has {field!r}.'
    return ''
