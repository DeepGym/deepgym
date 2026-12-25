"""Tests for which runs the DeepGym UI shows: every error type the library writes, sorted into
those it shows and those it leaves out, in Python and in the stores' SQL."""

import sqlite3
from contextlib import closing

import pytest

from deepgym.console.shown import SHOWN_ERROR_SQL, ui_shows, ui_shows_result
from deepgym.models import AMBIGUOUS_FAULT_ERRORS, MODEL_FAULT_ERRORS, is_verdict
from tests.error_type_scan import written_error_types
from tests.trace_samples import graded_trace, unjudged_trace

PLAIN_FAILS = frozenset(
    {'invalid_patch', 'patch_apply_failed', 'test_infra_tampering', 'solution_timeout',
     'solution_error'}
)  # fmt: skip
"""The solver's own faults: its judged 0 is shown, as a plain fail."""
ERROR_TYPES = [None, *sorted(written_error_types() | MODEL_FAULT_ERRORS)]
"""No error, every error type the library writes, and the model faults it documents."""


@pytest.mark.parametrize('error_type', ERROR_TYPES)
def test_only_a_run_judged_on_its_own_output_is_shown(error_type: str | None) -> None:
    graded = is_verdict(1, error_type)

    assert ui_shows(graded, error_type) == (error_type is None or error_type in PLAIN_FAILS)
    # Not graded yet, or graded with no verdict.
    assert not ui_shows(None, error_type)
    assert not ui_shows(False, error_type)


@pytest.mark.parametrize('error_type', ERROR_TYPES)
def test_the_stores_leave_out_the_error_types_python_leaves_out(error_type: str | None) -> None:
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.execute('CREATE TABLE runs (error_type TEXT)')
        conn.execute('INSERT INTO runs VALUES (?)', (error_type,))
        kept = conn.execute(f'SELECT COUNT(*) FROM runs WHERE {SHOWN_ERROR_SQL}').fetchone()[0]

    assert kept == (error_type not in AMBIGUOUS_FAULT_ERRORS)


def test_a_trace_is_shown_once_graded_with_a_verdict() -> None:
    assert ui_shows_result(graded_trace().result)
    assert not ui_shows_result(unjudged_trace().result)
    assert not ui_shows_result(None)
