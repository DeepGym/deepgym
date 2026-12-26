"""Trace files and every copy made of them (stored episodes, exports, datasets) hold every
key and string redacted but the trace schema's own: each event still loads as written, a
value an earlier event revealed is hidden in later ones, and a redaction that fails costs
the recording and its grade nothing."""

import json
import re
import sqlite3

import pytest

from deepgym import DeepGym
from deepgym.console import record_episode
from deepgym.dataset import DatasetSpec, build_dataset, write_dataset
from deepgym.glossary import NO_VERDICT_REASONS
from deepgym.json_reading import json_object
from deepgym.models import (
    MODEL_FAULT_ERRORS,
    Action,
    CaseResult,
    MultiTurnEnvironment,
    Observation,
    RunResult,
    Trajectory,
)
from deepgym.redaction import MARK, redactor
from deepgym.traces import Trace, TraceMessage, export_traces, load_trace, write_trace
from deepgym.traces.redacted import redacted_event
from deepgym.traces.schema import json_text, sha256_text
from tests.agents.test_api import local_trace
from tests.agents.test_single_turn_redaction import _Grader, _single_turn
from tests.agents.test_trace_redaction import KEY, REDACTED, SAID
from tests.test_dataset import _trace

PASSWORD = 'Xk9mQ2vLp7RtZ8wq'  # found only by the name before it
REVEALED = f'DB_PASSWORD={PASSWORD}\n'


def test_the_task_and_the_first_observation_are_redacted(tmp_path):
    env = MultiTurnEnvironment(task=f'Use {KEY}.', setup_code=f'print({REVEALED!r})')
    with local_trace(env, tmp_path / 't.jsonl') as tr:
        tr.start()

    written = (tmp_path / 't.jsonl').read_text()
    assert KEY not in written and PASSWORD not in written
    trace = load_trace(tmp_path / 't.jsonl')
    assert (
        trace.task == f'Use {MARK}.' and f'DB_PASSWORD={MARK}' in trace.initial_observation.content
    )


def test_a_recorded_run_keeps_the_code_it_shows_and_hides_the_key_beside_it(tmp_path):
    code = 'd = pathlib.Path(sys.argv[1])\nkey = key.strip()\ntoken_type = "content-type"\n'
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    shown = Observation(content=f'{code}DB_PASSWORD={KEY}\n', step=0)
    raw = trace.model_copy(update={'initial_observation': shown})

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    assert written.initial_observation.content == f'{code}DB_PASSWORD={MARK}\n'


# What the framework sets, found as a value: a model-fault error type, a sandbox id, the
# agent's name and part of the task's hash, each on the trace below.
FIXED = ['solution_error', 'sandbox-0042', 'anthropic-completion', sha256_text('Answer')[:16]]


@pytest.mark.parametrize(
    'value',
    ['timestamp', 'observation', 'assistant', 'eventstep', 'error_type', 'final_reply', *FIXED],
)
def test_a_found_value_that_names_a_field_or_a_fixed_value_changes_only_data(tmp_path, value):
    config = f'password: {value}\n'  # found by its name, as a config file or an issue shows it
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    ids = {'error_type': 'solution_error', 'sandbox_id': 'sandbox-0042'}
    issue = f'Exports come back unsorted although the config says:\n  {config}'
    shown = Observation(content=config, step=0)
    graded = trace.result.model_copy(update=ids)
    update = {'task': issue, 'initial_observation': shown, 'result': graded, 'final_reply': 'Done.'}
    raw = trace.model_copy(update=update)

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    assert written.task == issue.replace(value, MARK)
    assert written.initial_observation.content == f'password: {MARK}\n'
    kept = {'task', 'initial_observation'}
    assert written.model_dump(exclude=kept) == raw.model_dump(exclude=kept)
    assert written.has_verdict == raw.has_verdict


KNOWN_ERROR_TYPES = sorted({*MODEL_FAULT_ERRORS, *NO_VERDICT_REASONS})


@pytest.mark.parametrize('error_type', [*KNOWN_ERROR_TYPES, f'bad {KEY}'])
def test_an_error_type_reads_back_with_the_verdict_it_was_graded_with(tmp_path, error_type):
    trace, _ = _single_turn(_Grader(score=0.0), 'fine', 'completed', tmp_path / 'first.jsonl')
    graded = trace.result.model_copy(update={'error_type': error_type})
    # The task reveals it as a value, so redaction would find a known one in the grade too.
    raw = trace.model_copy(update={'task': f'password: {error_type}\n', 'result': graded})

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    assert written.has_verdict == raw.has_verdict
    known = error_type in KNOWN_ERROR_TYPES
    assert written.result.error_type == (error_type if known else MARK)


def test_every_key_and_string_but_the_schemas_own_is_redacted(tmp_path):
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    said = f'with {KEY}'
    summaries = {'input_summary': said, 'expected_summary': said, 'actual_summary': said}
    case = CaseResult(id=said, passed=False, error=said, **summaries)  # the verifier's own id
    # Free-form fields hold it as a key as well as a value.
    texts = {'output': said, 'stderr': said, 'metrics': {'a': said, said: [{'c': said}]}}
    graded = {'details': said, 'metrics': {said: said}, 'cases': [case.model_dump()]}
    payload = json_text({said: [{'type': 'tool_use', 'input': {said: said}}]})
    messages = (
        TraceMessage(role='user', content=said, weight_version=said),
        TraceMessage(role='tool', content='{"note": "JSON with spaces", "n": 1}'),
        TraceMessage(role='assistant', content=payload),
    )
    metadata = {'exit_code': 0, 'note': said, said: 1}
    shown = Observation(content=said, step=1, done=True, screenshot=said, metadata=metadata)
    step = trace.steps[0].model_copy(
        update={
            'action': Action(action_type='code', content=said),
            'messages': messages,
            'observation': shown,
            'error': said,
            'step_verifier': {**graded, said: said, 'error_type': 'solution_error'},
        }
    )
    agent = trace.provenance.agent.model_copy(update={'sampling': {said: said}, 'version': said})
    update = {
        'task': said,
        'provenance': trace.provenance.model_copy(update={'agent': agent}),
        'initial_observation': Observation(content=said, step=0),
        'steps': (step,),
        'unattached_messages': (TraceMessage(role='assistant', content=said),),
        'final_reply': said,
        'files_unlisted': said,
        'result': trace.result.model_copy(update={**texts, 'cases': [case]}),
        'error': said,
    }
    raw = trace.model_copy(update=update)

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    # Each copy of the key is replaced but in the step's action and screenshot, kept whole,
    # and nothing else changes, byte for byte.
    expected = Trace.model_validate_json(json_text(raw).replace(KEY, MARK))
    whole = {'steps': {0: {'action': True, 'observation': {'screenshot'}}}}
    assert written.model_dump(exclude=whole) == expected.model_dump(exclude=whole)
    assert written.steps[0].action == step.action
    assert written.steps[0].observation.screenshot == said


@pytest.mark.parametrize(
    'content,still_json',
    [
        (f'{{"a": "{KEY}", "a": "x"}}', False),  # the parse would keep only "x"
        (f'{{\n  "DB_PASSWORD": "{PASSWORD}"\n}}', True),  # a config line in the raw text only
        ('{\n  "DB_PASSWORD": 4815162342\n}', True),  # a number: the string [REDACTED]
        (f'{{\n  "auth_code": 4815162342,\n  "text": "{KEY}"\n}}', True),  # and a key
    ],
    ids=['repeated key', 'config line', 'number', 'number and key'],
)
def test_a_value_only_a_payloads_raw_text_shows_is_redacted(tmp_path, content, still_json):
    trace, _ = _single_turn(_Grader(), 'fine', 'completed', tmp_path / 'first.jsonl')
    shown = trace.steps[0].messages[0].model_copy(update={'content': content})
    step = trace.steps[0].model_copy(update={'messages': (shown, trace.steps[0].messages[1])})

    written = load_trace(write_trace(trace.model_copy(update={'steps': (step,)}), tmp_path / 't'))

    said = written.steps[0].messages[0].content
    assert MARK in said and not any(value in said for value in (KEY, PASSWORD, '4815162342'))
    assert (json_object(said) is not None) is still_json


def test_a_payload_whose_parse_hides_nothing_is_written_as_its_redacted_raw_text():
    # A value an earlier event revealed shows only in how a number is written, not in its parse.
    content = '{"n": 4.9217366183e10}'
    event = {'messages': [{'role': 'assistant', 'content': content}]}

    written = redacted_event(event, redactor({'9217366183e10'}))

    assert written['messages'][0]['content'] == '{"n": 4.[REDACTED]}'


def test_screenshots_are_written_whole(tmp_path):
    # A run in base64 that redaction would take for a key, as a large screenshot can hold.
    shot = 'iVBORw0KGgo+AIza' + 'B' * 35 + '+AAAA'
    trace, _ = _single_turn(_Grader(), SAID, 'completed', tmp_path / 'first.jsonl')
    shown = Observation(content=shot, step=0, screenshot=shot)
    step = trace.steps[0].model_copy(update={'observation': shown.model_copy(update={'step': 1})})
    raw = trace.model_copy(update={'initial_observation': shown, 'steps': (step,)})

    written = load_trace(write_trace(raw, tmp_path / 't.jsonl'))

    for observation in (written.initial_observation, written.steps[0].observation):
        assert observation.screenshot == shot
        assert observation.content == f'iVBORw0KGgo+{MARK}+AAAA'


def test_a_redaction_that_fails_hides_each_text_whole_and_changes_no_grade(
    monkeypatch, tmp_path, caplog
):
    def broken(*args: object, **kwargs: object) -> None:
        raise RecursionError(f'nested too deep in {KEY}')

    monkeypatch.setattr('deepgym.traces.redacted.redact_json', broken)
    verdict = '{"score": 1.0, "passed": True, "details": "fine", "metrics": {"runs": 1}}'
    passes = f'import json\nprint(json.dumps({verdict}))\n'
    env = MultiTurnEnvironment(task='Answer.', final_verifier_code=passes)
    with local_trace(env, tmp_path / 't.jsonl') as tr:
        tr.start()
        tr.step(Action(action_type='bash', content='echo hello'))
        tr.reply('Done.')
        grade = tr.score()

    assert (grade.score, grade.has_verdict, grade.output) == (1.0, True, 'fine')
    trace = load_trace(tmp_path / 't.jsonl')
    assert (trace.result.score, trace.has_verdict, trace.result.output) == (1.0, True, MARK)
    assert trace.task == trace.final_reply == trace.steps[0].observation.content == MARK
    assert trace.steps[0].observation.metadata == {'exit_code': 0}  # the session's own key
    assert (grade.metrics, trace.result.metrics) == ({'runs': 1}, {MARK: 1})  # a data key
    assert trace.steps[0].action.content == 'echo hello'
    # Each failed event is logged by its error's type and a count, never by its content.
    warned = [r.getMessage() for r in caplog.records if r.name == 'deepgym.traces.redacted']
    shape = re.compile(r'Trace redaction failed \(RecursionError\), (\d+) texts hidden')
    assert sum(int(shape.fullmatch(message)[1]) for message in warned) > 0


def test_an_episode_stored_without_a_trace_is_redacted_with_its_score(tmp_path):
    typed = Action(action_type='type', content=SAID)  # what a replay types again
    trajectory = Trajectory(
        steps=[(Observation(content=f'{SAID}\n{REVEALED}', step=0), typed)],
        final_observation=Observation(content=f'Connected with {PASSWORD}.', step=1, done=True),
    )
    passed = RunResult(
        score=1.0,
        passed=True,
        output=f'{SAID} {PASSWORD}',
        stderr=SAID,
        exit_code=0,
        execution_time_ms=1.0,
        sandbox_id='none',
    )

    record_episode(trajectory, passed, db_path=tmp_path / 'console.db')
    with sqlite3.connect(tmp_path / 'console.db') as db:
        frames, result, score = db.execute('SELECT frames, result, score FROM episodes').fetchone()
    assert KEY not in result and PASSWORD not in result and REDACTED in result and score == 1.0
    # Only the action keeps the key, whole, as in a trace.
    first, last = json.loads(frames)
    assert first['action']['content'] == SAID and frames.count(KEY) == 1
    assert PASSWORD not in frames and last['content'] == f'Connected with {MARK}.'


def test_a_trace_stored_written_or_exported_is_redacted_with_its_score(tmp_path):
    written, _ = _single_turn(DeepGym(mode='local'), SAID, 'output_limit', tmp_path / 's.jsonl')
    # A trace in hand as a loop of one's own could build it: the key in its first observation
    # (its replay frame) and a message, a value revealed by its name in that message, the value
    # bare in later events, and a passing score.
    said = written.steps[0].messages[1].model_copy(update={'content': f'{SAID}\n{REVEALED}'})
    step = written.steps[0].model_copy(update={'messages': (written.steps[0].messages[0], said)})
    first = written.initial_observation.model_copy(update={'content': SAID})
    output = f'{SAID} {PASSWORD}'
    passed = written.result.model_copy(update={'score': 1.0, 'passed': True, 'output': output})
    update = {'result': passed, 'steps': (step,), 'final_reply': f'Used {PASSWORD}.'}
    trace = written.model_copy(update={**update, 'initial_observation': first})

    write_trace(trace, tmp_path / 't.jsonl')
    record_episode(trace, db_path=tmp_path / 'console.db')
    with sqlite3.connect(tmp_path / 'console.db') as db:
        stored, frames, result, score = db.execute(
            'SELECT trace, frames, result, score FROM episodes'
        ).fetchone()
    export_traces([trace], 'jsonl', tmp_path / 'out.jsonl')
    exported = (tmp_path / 'out.jsonl').read_text()
    for text in (stored, frames, result, exported, (tmp_path / 't.jsonl').read_text()):
        assert KEY not in text and PASSWORD not in text and REDACTED in text
    assert score == 1.0 and json.loads(exported)['result']['score'] == 1.0


def test_a_dataset_of_a_trace_recorded_before_redaction_is_written_redacted(tmp_path):
    # As a trace file written before redaction loads. Its config value is found once the
    # password in it is [REDACTED], and the token glued to an echo of it only once that value
    # is, so redacting it twice gives other bytes: the dataset must hash the one it writes.
    echo = 'user1-p4ssw0rd9z-host7xghp_' + 'Q7w2E9r4T1y6U3i8O5p0' * 2
    config = f'DB_PASSWORD=p4ssw0rd9z\nconnstr=user1-p4ssw0rd9z-host7x\nvia {echo}'
    raw = _trace('t1', f'with {KEY}\n{config}')
    once = load_trace(write_trace(raw, tmp_path / 'once.jsonl'))
    assert load_trace(write_trace(once, tmp_path / 'twice.jsonl')) != once
    dataset = build_dataset([raw], DatasetSpec(test_ratio=0, val_ratio=0))

    write_dataset(dataset, tmp_path / 'ds', name='notes', version='1.0.0', formats=['atif'])

    files = [path.read_bytes() for path in (tmp_path / 'ds').rglob('*') if path.is_file()]
    assert len(files) > 2 and not any(KEY.encode() in data for data in files)
    assert not any(b'p4ssw0rd9z' in data for data in files)
    assert MARK in (tmp_path / 'ds' / 'train.jsonl').read_text()
