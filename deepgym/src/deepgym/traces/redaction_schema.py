"""What the trace redaction keeps of an event (see :mod:`deepgym.traces.redacted`): every
field of an event typed as the trace schema types it, the metadata keys the session writes,
what the framework sets, the two fields kept whole, and the fields that take only values
DeepGym defines."""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel

from deepgym._cli_worker import REASONING_EFFORTS
from deepgym.cli_runtime import VERSION_SOURCE
from deepgym.file_listing import ChangedFile
from deepgym.glossary import NO_VERDICT_REASONS, TERMINATION_WORDS
from deepgym.models import MODEL_FAULT_ERRORS, Observation, RunResult
from deepgym.traces.schema import (
    AgentMeta,
    EnvFingerprint,
    Provenance,
    TraceMessage,
    TraceStep,
    Usage,
)


class _Event(BaseModel):
    """Every field of a trace event (see ``TracedSession``) and of what an agent's result
    shows (see ``Episode.result``), typed as the trace schema types it. Never built: the
    redaction reads its fields."""

    event: str
    schema_version: str
    trace_id: str
    task: str
    provenance: Provenance
    observation: Observation
    step: TraceStep
    messages: tuple[TraceMessage, ...]
    usage: Usage
    cost_usd: float | None
    models: tuple[str, ...]
    version: str
    text: str | None
    files: tuple[ChangedFile, ...]
    reason: str
    result: RunResult
    error: str | None
    finished_at: AwareDatetime | None
    final_text: str


class _Metadata(BaseModel):
    """The keys the session writes in an observation's metadata (see ``Session.run_cli`` and
    ``Session._observe``), typed as it writes them; any other key is data. Never built."""

    exit_code: int | None
    stop_reason: str | None
    cli_version: str | None
    reasoning_effort: str | None
    version_source: str
    version_error: str | None
    web_search: bool


_METADATA = (Observation, 'metadata')

_FIXED = frozenset(
    {
        *((_Event, name) for name in ('event', 'schema_version', 'trace_id')),
        *((EnvFingerprint, f'{part}_sha256') for part in ('environment', 'task', 'verifier')),
        *((EnvFingerprint, name) for name in ('step_verifier_sha256', 'reference_sha256')),
        (EnvFingerprint, 'image_digest'),
        (AgentMeta, 'name'),
        (AgentMeta, 'model'),
        (RunResult, 'sandbox_id'),
    }
)
"""What the framework itself sets, kept as written: an event's name, schema version and
trace id, the provenance's hashes, the agent's name and model, and a grade's sandbox id."""

_WHOLE = frozenset({(TraceStep, 'action'), (Observation, 'screenshot')})
"""Kept whole on purpose: a step's action, which a replay runs again exactly as sent, and a
screenshot, which is image data that redaction could only break."""

_ALLOWED = {
    (RunResult, 'error_type'): frozenset({*MODEL_FAULT_ERRORS, *NO_VERDICT_REASONS}),
    (_Metadata, 'stop_reason'): frozenset(TERMINATION_WORDS),  # every TerminationReason
    (_Metadata, 'reasoning_effort'): frozenset(REASONING_EFFORTS),
    (_Metadata, 'version_source'): frozenset({VERSION_SOURCE}),
}
"""Kept when DeepGym defines the value or it is empty, else replaced whole: a grade's error
type, which decides its verdict (so a trace reads back the verdict graded), and a CLI step's
labels."""

_Kind = type[BaseModel] | Literal['kept', 'text', 'data', 'payload', 'allowed']
"""What a value in an event is: a model, kept, a text, data, payload data, or allowed."""
