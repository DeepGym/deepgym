"""The trace redaction reads what it keeps from the trace models: nothing it names by hand
drifts from them, it knows the type of every key a trace file holds, and a constrained
text it redacts still meets its constraint."""

import json
from typing import Annotated

import pytest
from pydantic import Field, TypeAdapter

from deepgym.file_listing import ChangedFile
from deepgym.json_reading import json_object
from deepgym.json_walk import KeyPath, map_json
from deepgym.models import Action, MultiTurnEnvironment, Observation, RunResult
from deepgym.redaction import MARK, redactor
from deepgym.traces import (
    AgentMeta,
    EnvFingerprint,
    TraceMessage,
    Usage,
    load_trace,
    redacted,
    write_trace,
)
from deepgym.traces.redacted import _checks, _fields, _meets, _placeholder, redacted_event
from deepgym.traces.redaction_schema import _ALLOWED, _FIXED, _WHOLE, _Event, _Metadata
from deepgym.traces.schema import TRACE_ID_PATTERN
from tests.agents.test_api import local_trace
from tests.agents.test_single_turn_redaction import _Grader, _single_turn
from tests.agents.test_trace_redaction import KEY


def _paths() -> dict[type, KeyPath]:
    """Every model the redaction walks from an event, by the shortest path to it."""
    paths, todo = {_Event: ()}, [_Event]
    while todo:
        model = todo.pop(0)
        for name, kind in _fields(model).items():
            if isinstance(kind, type) and kind not in paths:
                paths[kind] = (*paths[model], name)
                todo.append(kind)
    return paths


def _models() -> set[type]:
    return set(_paths())


def _at(path: KeyPath, fields: dict) -> dict:
    """An event holding *fields* at *path*."""
    for key in reversed(path):
        fields = {key: fields}
    return fields


FOUND = 'Fixed-value-0042'  # given as a known secret, as an earlier event's found value is
# Named here, not read from the redaction, so a field dropped from it fails its own case.
FIXED_FIELDS = [
    *((_Event, name) for name in ('event', 'schema_version', 'trace_id')),
    *((EnvFingerprint, f'{part}_sha256') for part in ('environment', 'task', 'verifier')),
    *((EnvFingerprint, name) for name in ('step_verifier_sha256', 'reference_sha256')),
    (EnvFingerprint, 'image_digest'),
    (AgentMeta, 'name'),
    (AgentMeta, 'model'),
    (RunResult, 'sandbox_id'),
]
ALLOWED_FIELDS = [
    (RunResult, 'error_type', 'solution_error'),
    (_Metadata, 'stop_reason', 'time_budget'),
    (_Metadata, 'reasoning_effort', 'xhigh'),
    (_Metadata, 'version_source', 'sandbox CLI --version'),
]


@pytest.mark.parametrize('model,name', FIXED_FIELDS)
def test_a_value_the_framework_sets_is_kept_when_it_is_a_found_value(model, name):
    event = {**_at(_paths()[model], {name: FOUND}), 'task': FOUND}

    written = redacted_event(event, redactor({FOUND}))

    assert written == {**_at(_paths()[model], {name: FOUND}), 'task': MARK}


@pytest.mark.parametrize('model,name,defined', ALLOWED_FIELDS)
def test_a_field_that_takes_only_deepgyms_values_keeps_one_and_hides_any_other(
    model, name, defined
):
    scrub = redactor({defined, KEY})  # each a found value, as an earlier event can reveal it
    for value, written in ((defined, defined), (KEY, MARK), (f'{defined} {KEY}', MARK)):
        assert redacted_event(_at(_paths()[model], {name: value}), scrub) == _at(
            _paths()[model], {name: written}
        )


def test_an_empty_value_in_a_field_that_takes_only_deepgyms_values_is_written_empty() -> None:
    # It holds nothing to hide: never the mark, nor one of DeepGym's values in its place.
    for model, name, _ in ALLOWED_FIELDS:
        event = _at(_paths()[model], {name: ''})
        assert redacted_event(event, redactor(())) == event, name


def test_every_field_name_found_as_a_value_stays_a_key():
    names = {name for model in _models() for name in _fields(model)}
    # Known secrets as short as a name are replaced wherever a string is redacted.
    scrub = redactor(names)
    for model, path in _paths().items():
        event = _at(path, dict.fromkeys(_fields(model), 0))
        assert redacted_event(event, scrub) == event, model


def _leaves(line: str) -> list[str]:
    """The keys and strings of one trace record, in order."""
    leaves: list[str] = []

    def keep(text: str, _path: KeyPath) -> str:
        leaves.append(text)
        return text

    map_json(json.loads(line), keep, keep)
    return leaves


def test_every_schema_word_and_run_of_a_trace_found_as_a_value_changes_only_texts(tmp_path):
    trace, grade = _single_turn(_Grader(score=0.0), 'wrong', 'completed', tmp_path / 'plain.jsonl')
    words = {name for model in _models() for name in _fields(model)}
    for line in (tmp_path / 'plain.jsonl').read_text().splitlines():  # as one stream shows
        leaves = [leaf for leaf in _leaves(line) if len(leaf) < 40]
        words |= {''.join(leaves[at : at + size]) for size in (2, 3) for at in range(len(leaves))}
    plain = sorted(word for word in words if not set(word) & set(' \t\n"\'`,+\\$<{%.'))
    found = ''.join(f'PASSWORD_{number}={word}\n' for number, word in enumerate(plain))
    texts = {'task': found, 'initial_observation': Observation(content=found, step=0)}
    raw = trace.model_copy(update={**texts, 'final_reply': found})

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    assert written.task.count(MARK) > 100 and 'PASSWORD_0=' in written.task
    # Only texts change: those planted, and the provider payloads, whose keys are data.
    payloads = {'__all__': {'messages': {'__all__': {'content'}}}}
    texts = {'task': True, 'initial_observation': True, 'final_reply': True, 'steps': payloads}
    assert written.model_dump(exclude=texts) == raw.model_dump(exclude=texts)
    is_json = [
        [json_object(m.content) is not None for m in t.steps[0].messages] for t in (written, raw)
    ]
    assert is_json[0] == is_json[1] == [False, True]  # the prompt, then the model's payload
    assert (written.has_verdict, written.result.score) == (grade.has_verdict, 0.0)


def test_the_metadata_keys_the_session_writes_are_kept_when_found(tmp_path):
    with local_trace(MultiTurnEnvironment(task='Fix it.'), tmp_path / 't.jsonl') as tr:
        tr.start()
        tr.step(Action(action_type='bash', content='echo TOKEN=exit_code'))
        tr.step(Action(action_type='bash', content='echo hello; exit 3'))

    steps = load_trace(tmp_path / 't.jsonl').steps
    assert f'TOKEN={MARK}' in steps[0].observation.content
    assert [step.exit_code for step in steps] == [0, 3]


def test_each_field_the_redaction_keeps_by_name_is_a_field_of_the_trace_models():
    named = {*_FIXED, *_WHOLE, *_ALLOWED}
    assert all(model in _models() and name in model.model_fields for model, name in named)
    # Each is tested above: a field added to the redaction needs its case there too.
    assert _FIXED == set(FIXED_FIELDS)
    assert _ALLOWED.keys() == {(model, name) for model, name, _ in ALLOWED_FIELDS}


def test_a_number_in_a_typed_field_is_kept_when_it_is_a_found_value(tmp_path):
    # Only a payload's numbers are redacted: a float field cannot hold [REDACTED].
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    graded = trace.result.model_copy(update={'reward_components': {'tests': 49217366183.0}})
    raw = trace.model_copy(update={'task': 'TOKEN=49217366183\n', 'result': graded})

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    assert written.task == f'TOKEN={MARK}\n'
    assert written.result.reward_components == {'tests': 49217366183.0}


def test_each_key_of_a_trace_file_is_an_event_field(tmp_path):
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    every_event = {
        'unattached_messages': trace.steps[0].messages,
        'unattached_usage': Usage(),
        'usage_complete': False,
        'final_reply': 'Done.',
        'files_changed': (ChangedFile(path='notes.txt', change='created', size_bytes=1),),
        'files_unlisted': 'no listing',
    }

    path = write_trace(trace.model_copy(update=every_event), tmp_path / 't.jsonl')

    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert len({event['event'] for event in events}) == 11
    assert all(set(event) <= set(_Event.model_fields) for event in events)


def test_a_constrained_text_redaction_breaks_gets_a_placeholder_that_meets_it():
    trace_id = TypeAdapter(Annotated[str, Field(pattern=TRACE_ID_PATTERN)])
    assert not _meets(trace_id, f'run-{MARK}')  # what redacting part of an id would leave
    assert _placeholder(trace_id) == 'REDACTED' and _meets(trace_id, 'REDACTED')
    # Each constrained text of the trace models has a placeholder its constraint accepts.
    checks = [check for model in _models() for check in _checks(model).values()]
    assert checks and all(_meets(check, _placeholder(check)) for check in checks)


def test_a_constrained_text_is_written_as_its_placeholder(monkeypatch, tmp_path):
    # No text the redaction rewrites has a pattern today: give a weight version one.
    pattern = TypeAdapter(Annotated[str, Field(pattern=TRACE_ID_PATTERN)])
    checks = {TraceMessage: {'weight_version': pattern}}
    monkeypatch.setattr(redacted, '_checks', lambda model: checks.get(model, {}))
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    versioned = trace.steps[0].messages[0].model_copy(update={'weight_version': f'run-{KEY}'})
    step = trace.steps[0].model_copy(update={'messages': (versioned, trace.steps[0].messages[1])})

    written = load_trace(write_trace(trace.model_copy(update={'steps': (step,)}), tmp_path / 't'))

    assert written.steps[0].messages[0].weight_version == 'REDACTED'  # not run-[REDACTED]
