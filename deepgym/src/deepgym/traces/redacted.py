"""Redact what leaves an agent run, event by event, by the trace schema: the one redaction of
traces, stored episodes, runs and job episodes, and agent results. What it keeps is listed in
:mod:`deepgym.traces.redaction_schema`.

Every key and every string of an event is redacted, but the schema's own: the field names
of its models (read from the models), values whose type is a ``Literal``, an enum, a number
or a time, what the framework itself sets (:data:`_FIXED`), the two fields kept whole on
purpose (:data:`_WHOLE`), and a value DeepGym defines in a field that takes only those
(:data:`_ALLOWED`; any other but an empty one is replaced whole, so no verdict changes).
Anything else is data: a free-form field's keys (metrics, a step verifier's output, metadata
the session did not write, sampling settings, a provider payload) as well as its strings,
and a payload's numbers. A string redaction would leave breaking its field's constraint
becomes a placeholder that meets it, so the event still validates.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from datetime import datetime
from enum import Enum
from types import NoneType, UnionType
from typing import Annotated, Literal, Union, cast, get_args, get_origin

from pydantic import AwareDatetime, BaseModel, JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

from deepgym.json_reading import json_object
from deepgym.json_redaction import json_rewritten, redact_json
from deepgym.json_walk import KeyPath, map_json
from deepgym.models import Observation, RunResult, Trajectory
from deepgym.redaction import MARK, Scrub, redactor
from deepgym.traces.redaction_schema import (
    _ALLOWED,
    _FIXED,
    _METADATA,
    _WHOLE,
    _Event,
    _Kind,
    _Metadata,
)

logger = logging.getLogger(__name__)


def redacted_event(event: Mapping[str, object], scrub: Scrub) -> dict[str, JsonValue]:
    """*event* as JSON, its keys and strings redacted by *scrub* but the schema's own.

    A message content that is a JSON object (a provider payload) is redacted as one, keys,
    strings and numbers, with its raw text in the same call (see :func:`_redacted`).
    Redaction never fails an event: if it raises, every key and string it would redact is
    replaced whole, and a warning gives the error's type and how many it replaced.

    Args:
        event: One trace event, models included.
        scrub: The redaction (see :func:`deepgym.redaction.redactor`). A carrying one hides
            what it found in earlier events in this one too.

    Returns:
        The event to write.
    """
    try:
        return _redacted(to_jsonable_python(event, inf_nan_mode='null'), scrub)
    except Exception as exc:  # nothing may fail the recording, or the grade that follows it
        hidden = 0

        def hide(value: str, data: bool) -> str:
            nonlocal hidden
            hidden += data
            return MARK if data else value

        clean = map_json(
            to_jsonable_python(event, inf_nan_mode='null'),
            lambda text, path: _settled(hide(text, _is_data(path)), path),
            lambda name, path: hide(name, _is_data_key(path)),
        )
        logger.warning('Trace redaction failed (%s), %d texts hidden', type(exc).__name__, hidden)
        return clean


def redact_trajectory(
    trajectory: Trajectory, result: RunResult | None = None
) -> tuple[Trajectory, RunResult | None]:
    """A copy of *trajectory*, and of *result*, redacted as a trace's observation and result
    events are: each observation in order, then the result, with one carrying redactor that
    starts from what its CLI runs hid. The copy keeps those values (in a private attribute,
    see :class:`~deepgym.hidden_kept.HiddenKept`), so a result recorded with it later is
    redacted with them too. Actions are kept whole, as in a trace."""
    scrub = redactor(trajectory.hidden, carry=True)

    def redacted(observation: Observation) -> Observation:
        record = redacted_event({'observation': observation}, scrub)['observation']
        return Observation.model_validate(record)

    steps = [(redacted(shown), action.model_copy(deep=True)) for shown, action in trajectory.steps]
    final = trajectory.final_observation
    update = {'steps': steps, 'final_observation': None if final is None else redacted(final)}
    if result is not None:
        result = RunResult.model_validate(redacted_event({'result': result}, scrub)['result'])
    return trajectory.model_copy(deep=True, update=update), result


def redact_outcome(
    result: RunResult, error: str | None = None, scrub: Scrub | None = None
) -> tuple[RunResult, str | None]:
    """A copy of a grade *result*, and of the *error* that came with it, for a store to keep:
    redacted as one trace event, so a value found in either is hidden in both. A carrying *scrub*
    hides what it found before, too (see :func:`redacted_event`).

    A result that can't be read as an event (its metrics, the only free-form JSON it holds,
    nested deeper than pydantic serializes inside one, say) is redacted without its metrics,
    and a warning gives the error's type: the copy keeps its verdict and never holds what was
    not read.
    """
    scrub = scrub or redactor(())
    try:
        record = redacted_event({'result': result, 'error': error}, scrub)
    except ValueError as exc:
        logger.warning('Result redaction failed (%s), its metrics left out', type(exc).__name__)
        shallow = result.model_copy(update={'metrics': None})
        record = redacted_event({'result': shallow, 'error': error}, scrub)
    return RunResult.model_validate(record['result']), cast(str | None, record['error'])


def redact_error(error: str, scrub: Scrub | None = None) -> str:
    """A copy of *error* for a store to keep, redacted as a trace's error is (see
    :func:`redacted_event`), by a trace's own carrying *scrub* if given, so it hides all that
    trace hid as well: all of it is ``[REDACTED]`` if redaction fails."""
    return cast(str, redacted_event({'error': error}, scrub or redactor(()))['error'])


def _redacted(record: dict[str, JsonValue], scrub: Scrub) -> dict[str, JsonValue]:
    """*record* redacted, each payload message parsed for it and written back as a CLI's JSON
    line is (see :func:`deepgym.json_redaction.redact_output`), its numbers too."""
    payloads = {}
    for index, message in enumerate(_messages(record)):
        if (payload := json_object(message['content'])) is not None:
            payloads[index] = message['content'], payload
            message['content'] = payload
    # Each payload's raw text goes in the same call: a value only it shows (a `"name":
    # "value"` line of indented JSON) is found, and hidden in the payload's parse as well.
    raw = [written for written, _ in payloads.values()]
    scrubbed, *raw_clean = redact_json(
        [record, *raw],
        scrub,
        texts=_is_data,
        keys=_is_data_key,
        numbers=lambda path: _kind_at(path) == 'payload',
    )
    clean = map_json(scrubbed, _settled)
    for index, (_, payload), text in zip(payloads, payloads.values(), raw_clean, strict=True):
        message = _messages(clean)[index]
        message['content'] = json_rewritten(payload, message['content'], text)
    return clean


def _messages(record: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    """The model messages in *record*: a step event's, or those of a messages event or an
    agent's result."""
    step = record.get('step')
    messages = (step if isinstance(step, dict) else record).get('messages')
    return messages if isinstance(messages, list) else []


def _settled(text: str, path: KeyPath) -> str:
    """*text* at *path* as its field lets it stand: a value :data:`_ALLOWED` does not allow
    replaced whole (an empty one holds nothing, and stays), and one breaking its field's
    constraint by a placeholder meeting it."""
    model = _kind_at(path[:-1])
    if not isinstance(model, type):  # free-form data, or a part kept whole
        return text
    if (allowed := _ALLOWED.get((model, path[-1]))) is not None:
        return text if not text or text in allowed else MARK
    check = _checks(model).get(path[-1])
    return text if check is None or _meets(check, text) else _placeholder(check)


def _is_data(path: KeyPath) -> bool:
    """Whether the string at *path* in an event is redacted: any not kept."""
    return _kind_at(path) not in ('kept', 'allowed')


def _is_data_key(path: KeyPath) -> bool:
    """Whether the key of the value at *path* in an event is redacted: any that is not a
    field name of the model holding it, in a part not kept."""
    above = _kind_at(path[:-1])
    if isinstance(above, type):
        return path[-1] not in _fields(above)
    return above != 'kept'


def _kind_at(path: KeyPath) -> _Kind:
    """What the value at *path* in an event is; a field no model has is data."""
    kind: _Kind = _Event
    for key in path:
        if isinstance(kind, type):
            kind = _fields(kind).get(key, 'data')
        elif kind == 'text':  # a provider payload parsed from it
            kind = 'payload'
    return kind


@functools.cache
def _fields(model: type[BaseModel]) -> dict[str, _Kind]:
    """What each field of *model* holds; a computed field's value is kept."""
    kinds: dict[str, _Kind] = dict.fromkeys(model.model_computed_fields, 'kept')
    for name, field in model.model_fields.items():
        if (model, name) in _FIXED | _WHOLE:
            kinds[name] = 'kept'
        elif (model, name) in _ALLOWED:
            kinds[name] = 'allowed'
        elif (model, name) == _METADATA:
            kinds[name] = _Metadata
        else:
            kinds[name] = _kind_of(field.annotation)
    return kinds


def _kind_of(annotation: object) -> _Kind:
    """What a value of type *annotation* is."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _kind_of(args[0])
    if origin is Literal:
        return 'kept'
    if origin in (Union, UnionType, tuple, list):
        kinds = {_kind_of(arg) for arg in args if arg not in (NoneType, Ellipsis)}
        return kinds.pop() if len(kinds) == 1 else 'data'
    if origin is None and annotation is str:
        return 'text'
    if origin is None and isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    if origin is None and isinstance(annotation, type) and issubclass(annotation, Enum):
        return 'kept'
    if annotation in (int, float, bool, datetime, AwareDatetime):
        return 'kept'
    return 'data'  # a dict, Any or JsonValue: free-form, its keys as well as its strings


@functools.cache
def _checks(model: type[BaseModel]) -> dict[str, TypeAdapter[str]]:
    """What each constrained text field of *model* must meet (a pattern or a length)."""
    return {
        name: TypeAdapter(Annotated[(str, *field.metadata)])
        for name, field in model.model_fields.items()
        if field.metadata and _fields(model)[name] == 'text'
    }


def _meets(check: TypeAdapter[str], text: str) -> bool:
    try:
        check.validate_python(text)
    except ValidationError:
        return False
    return True


def _placeholder(check: TypeAdapter[str]) -> str:
    """The redaction mark, or a plainer one, that meets *check*."""
    return next((mark for mark in (MARK, 'REDACTED') if _meets(check, mark)), MARK)
