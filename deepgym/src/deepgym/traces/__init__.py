"""Graded agent traces: capture episodes with provenance and export them as training data.

``dg.trace(env, AgentMeta(...))`` records an episode to ``~/.deepgym/traces`` (or
``$DEEPGYM_TRACES_DIR``) as it runs; ``export_traces`` and ``deepgym traces export``
turn traces into JSONL, Parquet, ATIF or SFT/RL rows.
"""

from deepgym.traces.atif import to_atif, write_atif
from deepgym.traces.capture import (
    TRACE_READ_ERRORS,
    TracedSession,
    is_trace_file,
    load_trace,
    read_summary,
    redact_trace,
    traces_dir,
    write_trace,
)
from deepgym.traces.copies import merge_copies
from deepgym.traces.export import ExportReport, export_traces, rl_row, summary_row
from deepgym.traces.schema import (
    TRACE_ID_PATTERN,
    TRACE_SCHEMA_VERSION,
    AgentMeta,
    EnvFingerprint,
    Provenance,
    Trace,
    TraceMessage,
    TraceStep,
    TraceSummary,
    Usage,
)

__all__ = [
    'TRACE_ID_PATTERN',
    'TRACE_READ_ERRORS',
    'TRACE_SCHEMA_VERSION',
    'AgentMeta',
    'EnvFingerprint',
    'ExportReport',
    'Provenance',
    'Trace',
    'TraceMessage',
    'TraceStep',
    'TraceSummary',
    'TracedSession',
    'Usage',
    'export_traces',
    'is_trace_file',
    'load_trace',
    'merge_copies',
    'read_summary',
    'redact_trace',
    'rl_row',
    'summary_row',
    'to_atif',
    'traces_dir',
    'write_atif',
    'write_trace',
]
