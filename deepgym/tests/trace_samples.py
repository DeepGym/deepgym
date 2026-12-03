"""Deterministic traces for the trace schema and exporter tests."""

import base64
import struct
import zlib
from datetime import datetime, timezone

from deepgym.models import Action, MultiTurnEnvironment, Observation, RunResult
from deepgym.traces import (
    AgentMeta,
    EnvFingerprint,
    Provenance,
    Trace,
    TraceMessage,
    TraceStep,
    Usage,
)

PNG = b'\x89PNG\r\n\x1a\n sample screenshot'
STARTED = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
TOO_DEEP = '[' * 3_000_000 + ']' * 3_000_000
"""JSON nested deeper than the json module reads on any stack: it raises RecursionError."""
BAD_STEP = '{"event": "step", "step": {"index": "x"}}\n'
"""A trace file line its summary counts as a step, and reading the file in full refuses."""


def png(width: int = 64, height: int = 40) -> bytes:
    """Return a real RGB PNG (a gradient), built at test time so no image sits in the repo."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))

    row = bytes(channel for x in range(width) for channel in (x * 255 // width, 110, 200))
    pixels = b''.join(b'\x00' + row for _ in range(height))  # filter type 0 per row
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', header)
        + chunk(b'IDAT', zlib.compress(pixels))
        + chunk(b'IEND', b'')
    )


ENV = MultiTurnEnvironment(
    name='write_notes',
    task='Write hello to notes/out.txt, then finish.',
    step_verifier_code='print(0.5)\n',
    final_verifier_code='import json\nprint(json.dumps({"score": 1.0, "passed": True}))\n',
    image='python:3.12-slim@sha256:' + 'ab' * 32,
)


def _at(seconds: int) -> datetime:
    return STARTED.replace(second=seconds)


def _provenance() -> Provenance:
    return Provenance(
        env=EnvFingerprint.of(ENV, variant=2, seed=7, reference='print("ref")\n'),
        agent=AgentMeta(
            name='react-shell',
            version='1.2.0',
            model='Qwen/Qwen3-8B',
            sampling={'temperature': 0.7, 'top_p': 0.95},
        ),
        provider='local',
        deepgym_version='0.4.1',
        started_at=STARTED,
    )


def _result(**overrides: object) -> RunResult:
    fields = {
        'score': 1.0,
        'passed': True,
        'output': 'notes/out.txt says hello',
        'stderr': '',
        'exit_code': 0,
        'execution_time_ms': 12.5,
        'sandbox_id': 'local-session',
    }
    return RunResult.model_validate(fields | overrides)


def graded_trace() -> Trace:
    """A scored three-step episode: a command, a rejected action, then done, with usage on
    each step and on a model call that led to no action."""
    shot = base64.b64encode(PNG).decode()
    return Trace(
        trace_id='trace0001',
        task=ENV.task,
        provenance=_provenance(),
        initial_observation=Observation(content='$ ', step=0, screenshot=shot),
        steps=(
            TraceStep(
                index=1,
                action=Action(
                    action_type='bash', content='mkdir -p notes && echo hello > notes/out.txt'
                ),
                messages=(
                    TraceMessage(role='system', content='You are a shell agent.'),
                    TraceMessage(role='user', content=f'{ENV.task}\n$ '),
                    TraceMessage(
                        role='assistant',
                        content='mkdir -p notes && echo hello > notes/out.txt',
                        token_ids=(11, 12, 13),
                        logprobs=(-0.25, -0.5, -0.125),
                    ),
                ),
                observation=Observation(content='', step=1, metadata={'exit_code': 0}),
                reward=0.5,
                step_verifier={'score': 0.5},
                timestamp=_at(1),
                duration_ms=40.0,
                usage=Usage(
                    input_tokens=1200,
                    output_tokens=40,
                    cache_read_tokens=800,
                    cache_write_tokens=300,
                    reasoning_tokens=12,
                ),
                cost_usd=0.0042,
            ),
            TraceStep(
                index=2,
                action=Action(action_type='write_file', path='notes/extra.txt', content='x'),
                messages=(
                    TraceMessage(role='tool', content='exit 0'),
                    TraceMessage(role='assistant', content='write notes/extra.txt'),
                ),
                applied=False,
                error="ActionError: Action 'write_file' not allowed here.",
                timestamp=_at(2),
                duration_ms=1.0,
                usage=Usage(
                    input_tokens=60, output_tokens=8, cache_read_tokens=2100, reasoning_tokens=3
                ),
                cost_usd=0.0011,
            ),
            TraceStep(
                index=3,
                action=Action(action_type='done'),
                messages=(
                    TraceMessage(role='user', content='write_file is not allowed.'),
                    TraceMessage(role='assistant', content='done'),
                ),
                observation=Observation(content='', step=2, done=True),
                reward=0.5,
                step_verifier={'score': 0.5},
                timestamp=_at(3),
                duration_ms=30.0,
                usage=Usage(
                    input_tokens=30, output_tokens=5, cache_read_tokens=2160, reasoning_tokens=0
                ),
                cost_usd=0.0009,
            ),
        ),
        result=_result(),
        unattached_usage=Usage(
            input_tokens=40, output_tokens=6, cache_read_tokens=2190, reasoning_tokens=2
        ),
        unattached_cost_usd=0.0008,
        finished_at=_at(4),
    )


def crashed_trace() -> Trace:
    """An episode cut off after one step, before scoring; no model messages or usage recorded."""
    first = graded_trace().steps[0]
    bare = first.model_copy(update={'messages': (), 'usage': None, 'cost_usd': None})
    return graded_trace().model_copy(
        update={
            'trace_id': 'trace0002',
            'steps': (bare,),
            'unattached_usage': None,
            'unattached_cost_usd': None,
            'result': None,
            'error': 'SandboxError: sandbox vanished',
            'finished_at': None,
        }
    )


def imported_trace() -> Trace:
    """The graded episode imported without its step verifier's fingerprint: only its steps'
    rewards say a step verifier graded it."""
    graded = graded_trace()
    env = graded.provenance.env.model_copy(update={'step_verifier_sha256': None})
    provenance = graded.provenance.model_copy(update={'env': env})
    return graded.model_copy(update={'trace_id': 'imported', 'provenance': provenance})


def unjudged_trace() -> Trace:
    """A finished episode whose final verifier failed to judge it."""
    return graded_trace().model_copy(
        update={
            'trace_id': 'trace0003',
            'result': _result(score=0.0, passed=False, error_type='sandbox_error', exit_code=2),
        }
    )
