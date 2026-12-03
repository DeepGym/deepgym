"""Write exported rows as Parquet, with a fixed schema per row shape (see :mod:`.export`)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.exceptions import DeepGymError
from deepgym.traces.schema import Usage, json_text

if TYPE_CHECKING:
    import pyarrow as pa

    from deepgym.traces.export import Row, RowShape


def write_parquet(records: Sequence[Row], out: Path, rows: RowShape) -> None:
    """Write *records* to *out* as Parquet, with a fixed schema per row shape.

    Args:
        records: Rows of one shape: :func:`.export.summary_row` or :func:`.export.rl_row`.
        out: The file to write.
        rows: Their shape, 'trace' or 'rl'.

    Raises:
        DeepGymError: If pyarrow isn't installed.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DeepGymError("Parquet export needs pyarrow: pip install 'deepgym[traces]'") from exc
    if rows == 'rl':
        records = [
            {
                **record,
                'steps': [
                    {
                        **step,
                        'action': {
                            **step['action'],
                            'events': [json_text(event) for event in step['action']['events']],
                            'arguments': json_text(step['action']['arguments']),
                        },
                    }
                    for step in record['steps']
                ],
            }
            for record in records
        ]
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(list(records), schema=_schema(rows)), out)


def _schema(rows: RowShape) -> pa.Schema:
    """Return the Parquet schema of a row shape (pyarrow must be importable)."""
    import pyarrow as pa

    usage = pa.struct([(name, pa.int64()) for name in Usage.model_fields])
    if rows == 'trace':
        return pa.schema([
            ('trace_id', pa.string()),
            ('env_name', pa.string()),
            ('env_variant', pa.int64()),
            ('agent', pa.string()),
            ('model', pa.string()),
            ('provider', pa.string()),
            ('status', pa.string()),
            ('has_verdict', pa.bool_()),
            ('truncated', pa.bool_()),
            ('score', pa.float64()),
            ('passed', pa.bool_()),
            ('steps', pa.int64()),
            ('usage', usage),
            ('cost_usd', pa.float64()),
            ('usage_complete', pa.bool_()),
            ('started_at', pa.string()),
            ('trace', pa.string()),
        ])  # fmt: skip
    message = pa.struct([
        ('role', pa.string()),
        ('content', pa.string()),
        ('token_ids', pa.list_(pa.int64())),
        ('logprobs', pa.list_(pa.float64())),
        ('weight_version', pa.string()),
    ])  # fmt: skip
    action = pa.struct([
        ('action_type', pa.string()),
        ('content', pa.string()),
        ('x', pa.int64()),
        ('y', pa.int64()),
        ('to_x', pa.int64()),
        ('to_y', pa.int64()),
        ('path', pa.string()),
        ('amount', pa.int64()),
        ('events', pa.list_(pa.string())),
        ('tool', pa.string()),
        ('arguments', pa.string()),
    ])  # fmt: skip
    step = pa.struct([
        ('message_index', pa.int64()),
        ('action', action),
        ('observation', pa.string()),
        ('screenshot', pa.string()),
        ('done', pa.bool_()),
        ('exit_code', pa.int64()),
        ('error', pa.string()),
        ('reward', pa.float64()),
        ('usage', usage),
        ('cost_usd', pa.float64()),
    ])  # fmt: skip
    return pa.schema([
        ('trace_id', pa.string()),
        ('data_source', pa.string()),
        ('agent', pa.string()),
        ('model', pa.string()),
        ('messages', pa.list_(message)),
        ('initial_observation', pa.string()),
        ('initial_screenshot', pa.string()),
        ('reward', pa.float64()),
        ('passed', pa.bool_()),
        ('step_rewards', pa.list_(pa.float64())),
        ('steps', pa.list_(step)),
        ('unattached_usage', usage),
        ('unattached_cost_usd', pa.float64()),
        ('usage', usage),
        ('cost_usd', pa.float64()),
        ('usage_complete', pa.bool_()),
        ('logprobs_complete', pa.bool_()),
        ('has_verdict', pa.bool_()),
        ('truncated', pa.bool_()),
    ])  # fmt: skip
