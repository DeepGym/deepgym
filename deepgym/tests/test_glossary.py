"""Tests for the plain words of deepgym.glossary and deepgym.qa.report.CHECK_WORDS: every name
the library writes has words, and the words follow ``has_verdict`` as the trace check does."""

import ast
import importlib
import inspect
import re
from types import ModuleType
from typing import get_args

import pytest

from deepgym.agents.base import TerminationReason
from deepgym.exceptions import (
    DeepGymError,
    IncompatibleTaskError,
    VerifierError,
    error_type_for,
)
from deepgym.glossary import (
    MODEL_FAULT_WORDS,
    NO_VERDICT_REASONS,
    TERMINATION_WORDS,
    no_verdict_reason,
)
from deepgym.models import MODEL_FAULT_ERRORS, RunResult
from deepgym.qa.harbor_constants import CONSTANT_KINDS
from deepgym.qa.report import CHECK_WORDS, QAReport, format_table
from deepgym.qa.trace_checks import no_verdict
from deepgym.sandboxes.protocol import SandboxTimeoutError
from tests.error_type_scan import SOURCE, written_error_types
from tests.trace_samples import graded_trace

ERROR_TYPES = sorted(MODEL_FAULT_WORDS.keys() | NO_VERDICT_REASONS.keys())


def _check_name(call: ast.Call, module: ModuleType) -> str | None:
    """The check name a ``QACheck(name=...)`` or ``earns_nothing(name, ...)`` call passes."""
    if not isinstance(call.func, ast.Name):
        return None
    if call.func.id == 'QACheck':
        named = next((kw.value for kw in call.keywords if kw.arg == 'name'), None)
    elif call.func.id == 'earns_nothing' and call.args:
        named = call.args[0]
    else:
        return None
    if isinstance(named, ast.Constant):
        return named.value
    # A module constant such as MUTANTS_CHECK; a local variable is named elsewhere too.
    value = getattr(module, named.id, None) if isinstance(named, ast.Name) else None
    return value if isinstance(value, str) else None


def _report_check_names() -> set[str]:
    """Every check name a saved QA report can carry: the gate's and the builder's."""
    modules = [f'deepgym.qa.{path.stem}' for path in (SOURCE / 'qa').glob('*.py')]
    names = {f'constant_{kind}' for kind in CONSTANT_KINDS}  # named in an f-string
    for name in [*modules, 'deepgym.factory.builder_gate']:
        module = importlib.import_module(name)
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.Call) and (check := _check_name(node, module)):
                names.add(check)
    return names


def test_every_error_type_the_library_writes_has_words() -> None:
    written = written_error_types() | MODEL_FAULT_ERRORS

    assert written - set(ERROR_TYPES) == set()


def test_the_scan_finds_names_wherever_they_are_written() -> None:
    # One name from each kind of place, so a scan that finds nothing cannot pass the test above.
    assert {
        'judge_error',  # a keyword argument
        'clone_failed',  # a dict in a runner's script
        'import_error',  # a local name in a verifier's script
        'interrupted',  # SQL
        'runtime_error',  # a built-in verifier
        'unknown_error',  # what error_type_for returns
        'model_mismatch',  # the Literal hint of Session.abandon
        'validation_uncertain',  # a helper's argument by position, in a runner's script
        'deadline_exceeded',  # a module constant
        'prompt_mismatch',  # a constant, through a .get default and a local name
    } <= written_error_types()


def test_only_model_faults_have_words_for_a_verdict() -> None:
    assert MODEL_FAULT_WORDS.keys() == MODEL_FAULT_ERRORS
    assert MODEL_FAULT_WORDS.keys().isdisjoint(NO_VERDICT_REASONS)


@pytest.mark.parametrize('exit_code', [1, 2])
@pytest.mark.parametrize('error_type', ERROR_TYPES)
def test_the_words_follow_has_verdict_as_the_trace_check_does(
    error_type: str, exit_code: int
) -> None:
    result = RunResult(
        score=0.0, passed=False, output='', stderr='', exit_code=exit_code,
        execution_time_ms=0.0, sandbox_id='s', error_type=error_type,
    )  # fmt: skip

    findings = no_verdict(graded_trace().model_copy(update={'result': result}))

    if result.has_verdict:
        assert findings == []
        assert MODEL_FAULT_WORDS[error_type].endswith('graded as a fail.')
    else:
        assert [finding.message for finding in findings] == [no_verdict_reason(error_type)]
        assert not re.search(r'scored|graded as a fail', no_verdict_reason(error_type))


def test_a_model_fault_without_a_verdict_reads_as_a_verifier_error() -> None:
    for error_type in MODEL_FAULT_ERRORS:
        assert no_verdict_reason(error_type) == NO_VERDICT_REASONS['verifier_error']


@pytest.mark.parametrize(
    ('raised', 'named'),
    [
        # LocalBackend.start_desktop: a desktop task on a backend with no display.
        (IncompatibleTaskError('Desktop environments need Daytona or E2B'), 'a desktop task'),
        # Session.run_cli: a CLI agent on a task whose allowed actions have no shell.
        (
            IncompatibleTaskError('CLI agents require bash or cli in allowed_actions'),
            'allows no shell',
        ),
        # Session.run_cli: a CLI agent on a task that keeps it from its model provider.
        (IncompatibleTaskError('CLI provider egress is disabled'), 'no calls to its model'),
        # DeepGym.run: a multi-turn task given one output.
        (IncompatibleTaskError('Multi-turn environments need an agent'), 'instead of an agent'),
        # build_image, Session.run_cli's web search switch, the HTTP API: the rest of the kind.
        (
            IncompatibleTaskError('daytona sandboxes boot registry images only'),
            "can't run on the backend or with the agent",
        ),
        # A verifier's own failure reads as a verifier error.
        (VerifierError('Verifier output is not valid JSON'), 'printed no valid verdict'),
        # SandboxBackend.stop_agent, through finalize_cli: the teardown command timed out.
        (SandboxTimeoutError('Command exceeded 30s timeout'), "a CLI agent's processes"),
        # Session.start, through the backend's exec: the setup script outran setup_timeout.
        (SandboxTimeoutError('Command exceeded 60s timeout'), "environment's setup"),
    ],
)
def test_the_words_for_a_failure_name_where_it_came_from(raised: DeepGymError, named: str) -> None:
    """Each failure that error_type_for files under a name is one its words cover."""
    assert named in no_verdict_reason(error_type_for(raised))


def test_a_verifier_out_of_time_is_told_from_one_that_failed() -> None:
    late = VerifierError('The verifier timed out before it read the work')
    late.__cause__ = SandboxTimeoutError('Command exceeded 30s timeout')

    assert "before it was seen to read the agent's answer" in no_verdict_reason(
        error_type_for(late)
    )
    assert 'time' not in NO_VERDICT_REASONS['verifier_error']


def test_every_termination_reason_has_words_that_claim_no_grade() -> None:
    assert TERMINATION_WORDS.keys() == set(get_args(TerminationReason))
    for words in TERMINATION_WORDS.values():
        assert not re.search(r'scor|grad|verdict|judg', words, re.IGNORECASE), words


def test_every_check_a_report_can_carry_has_words() -> None:
    assert _report_check_names() - CHECK_WORDS.keys() == set()


def test_the_scan_finds_checks_named_each_way() -> None:
    assert {
        'load',  # a string
        'unchanged_fails',  # a module constant of its own
        'mutants_killed',  # a constant of the report module
        'workspace_junk',  # earns_nothing
        'wrong_artifact_coverage',  # the builder's
    } <= _report_check_names()


def test_the_table_legend_reads_the_check_words() -> None:
    table = format_table([QAReport.from_run('fizzbuzz', [])])
    legend = table.split('Columns:\n')[1].split('\nCells:')[0].splitlines()

    assert len(legend) == 12
    for line in legend:
        header, words = line.split(maxsplit=1)
        assert words in CHECK_WORDS.values(), header
