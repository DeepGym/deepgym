"""What a run proves in QA, and why some prove nothing."""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import computed_field

from deepgym.exceptions import DeepGymError, is_infrastructure_failure
from deepgym.glossary import no_verdict_reason
from deepgym.models import AMBIGUOUS_FAULT_ERRORS, SCORE_TOLERANCE, RunResult
from deepgym.redaction import Scrub
from deepgym.sandbox import error_result

_SIGNALS = range(1, 65)
"""The signal numbers of Linux."""

_VERIFIER_ERRORS = frozenset({None, 'runtime_error', 'import_error', 'invalid_score'})
"""error_type values of a verifier that broke by itself (see ``NO_VERDICT_REASONS``), None for
one that exits 2 and names none. ``verifier_error`` and ``timeout`` are not among them: a slow
or starved machine can kill the verifier, lose its output or run its time out."""
_NO_RUNTIME = "No module named 'deepgym_solution'"
"""What Python says where that module of DeepGym's is not, as in a Docker session whose image has no
sudo. It stands in the traceback, also where a verifier raises an error of its own for it."""


_CLIENTS = frozenset({'e2b', 'modal', 'daytona'})
"""The packages of the sandbox providers' clients."""

_WRONG_CALLS = frozenset(
    {'InvalidArgumentException', 'InvalidError', 'DaytonaBadRequestError', 'DaytonaValidationError'}
)
"""Their errors for a call that is wrong in itself, which is a bug of ours or of the gym's."""


def lost_run(exc: Exception) -> RunResult:
    """The result of a run that *exc* ended, as a batch gives it, if *exc* says nothing about the
    gym: DeepGym reports that it could not judge the run, the provider or the network failed
    (see :func:`~deepgym.exceptions.is_infrastructure_failure`), or the provider's client reports
    that the sandbox did. Any other error is a bug, in DeepGym or in the gym.

    Raises:
        Exception: That *exc*, if it is a bug.
    """
    client = type(exc).__module__.partition('.')[0] in _CLIENTS
    if (
        isinstance(exc, DeepGymError)
        or is_infrastructure_failure(exc)
        or (client and type(exc).__name__ not in _WRONG_CALLS)
    ):
        return error_result(exc)
    raise exc


class _Unproven(RunResult):
    """A judged run that is no evidence in QA. All but its verdict is as the run left it."""

    cause: str
    """What else than the gym can have caused it, in words."""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def has_verdict(self) -> bool:
        """False, so QA reads it as it reads a run that nothing judged."""
        return False


def as_evidence(result: RunResult, *, must_pass: bool = False) -> RunResult:
    """Return *result*, without its verdict if its score may not be the gym's doing.

    In training these errors are the policy's judged 0, or breaking the sandbox would dodge
    the score. QA runs the gym's own answers and scripts of its own: no policy is there to
    break anything, so the 0 counts neither for the gym nor against it:

    * An error a provider can cause too (``AMBIGUOUS_FAULT_ERRORS``). A Harbor task whose
      tests ended and left no reward has one as well. Its tests graded the answer, so that
      0 stays.
    * For an answer that *must_pass* (the reference, a must_pass control, one in must_score/
      that has to earn something), a timeout and a killed verifier, which a slow machine or
      one short of memory causes too. Any other answer may hang, so there that 0 stays.

    A run that earned anything counts whatever its error: a verifier must not pay for one.
    But a solution that must pass and was stopped at its time limit may have earned a part
    only because its work was cut short, so it counts at full marks alone.
    """
    if not result.has_verdict:
        return result
    cause = _stopped(result) if must_pass else None
    if cause is None and result.score <= SCORE_TOLERANCE:
        cause = provider_cause(result) or (machine_cause(result) if must_pass else None)
    if cause is None:
        return result
    return _Unproven(**result.model_dump(exclude={'has_verdict'}), cause=cause)


def _stopped(result: RunResult) -> str | None:
    """Why a Harbor solution stopped at the agent's time limit proves nothing below full
    marks. Only Harbor runs record how the solution ended (see ``AgentRun.timed_out``). What
    cuts another run short, such as the environment's step limit, is the gym's own doing."""
    ran_out = result.truncated and 'agent_exit_code' in (result.metrics or {})
    if not ran_out or result.score >= 1 - SCORE_TOLERANCE:
        return None
    return 'It was stopped at its time limit, which a slow machine can cause too'


def provider_cause(result: RunResult) -> str | None:
    """Why a failed step or sandbox may have led to *result*'s 0, and not its verifier or tests,
    if one may have."""
    if result.error_type not in AMBIGUOUS_FAULT_ERRORS or _graded_by_tests(result):
        return None
    return f'It ended with {result.error_type}, which a sandbox provider can cause too'


SANDBOX_ERRORS = frozenset({'sandbox_error', 'unknown_error'})
"""The ``error_type`` of a run whose sandbox failed, or the provider's client."""


def sandbox_failed(result: RunResult) -> bool:
    """Whether *result*, as :func:`as_evidence` gives it, has no verdict because its sandbox failed
    or may have. Then it says nothing of the answer, nor of the verifier."""
    if result.has_verdict:
        return False
    failed = result.error_type in {*SANDBOX_ERRORS, 'sandbox_full'}
    return failed or provider_cause(result) is not None


def machine_cause(result: RunResult) -> str | None:
    """Why *result*'s verifier did not come to an end of its own once it had read the answer,
    if it did not: the time limit or a signal ended it."""
    if result.error_type == 'solution_timeout':
        return 'It ended with solution_timeout, which a slow machine can cause too'
    code = (result.metrics or {}).get('verifier_exit_code')
    if killed(code):
        return (
            f'Its verifier was killed (exit {code}), which a machine short of memory can cause too'
        )
    return None


_NO_RESULT = (
    'The judge gave no valid verdict',
    'Invalid result from the solution',
    'The verifier crashed handling the solution',
)
"""How DeepGym words the judged 0 of a verifier that gave no valid result once it had read the
answer. One that names ``solution_error`` itself has words of its own."""


def no_result(result: RunResult) -> str | None:
    """Why *result* does not show that its verifier judges, if it does not: it gave no valid
    result of its own on this answer. The answer may be why, so the 0 stands if any other run
    shows that the verifier works."""
    if cause := machine_cause(result):
        return cause
    exited = (result.metrics or {}).get('verifier_exit_code') is not None
    if exited or (result.error_type == 'solution_error' and result.output.startswith(_NO_RESULT)):
        return 'Its verifier ended without a valid result of its own'
    return None


def _graded_by_tests(result: RunResult) -> bool:
    """Whether a Harbor task's tests came to an end of their own, and DeepGym could then look
    for their reward (see :func:`deepgym.harbor.grading.grade`)."""
    metrics = result.metrics or {}
    code = metrics.get('tests_exit_code')
    return type(code) is int and not killed(code) and 'failure_kind' not in metrics


def killed(exit_code: object) -> bool:
    """Whether a signal ended a command: it exits with 128 plus the signal's number, and
    Python and E2B report one below 0. A script's ``exit -1`` is 255, an end of its own."""
    return type(exit_code) is int and (exit_code < 0 or exit_code - 128 in _SIGNALS)


def reference_judged(runs: Iterable[RunResult]) -> bool:
    """Whether every one of the reference's *runs* was judged, and there is one: the
    environment works."""
    judged = [as_evidence(run, must_pass=True).has_verdict for run in runs]
    return bool(judged) and all(judged)


def verifier_broke(result: RunResult) -> bool:
    """Whether *result* has no verdict because of the verifier's own error. Where DeepGym's module
    is missing, the place is wrong and not the verifier."""
    if result.has_verdict or isinstance(result, _Unproven):
        return False
    return result.error_type in _VERIFIER_ERRORS and _NO_RUNTIME not in result.output


_OUT_OF_TIME = (
    'The setup ran out of time, or the verifier did before it was seen to read the answer, so '
    'nothing was judged'
)
"""Why a ``timeout`` has no verdict. The glossary's words for it are mostly about the CLI of an
agent, which QA does not run."""


_MODE = re.compile(r"\bmode='(\w+)'")
"""The mode an error of the library asks its caller for. The commands take it as an option."""


def why_unproven(result: RunResult) -> str:
    """Say why *result* has no verdict, in the glossary's words. They call an error that
    training judges the agent's fault, so for one of those say what else can cause it. Their
    second sentence, if any, is about an agent, which QA does not run. A run that DeepGym
    refused says itself what the gym needs, such as ``--mode e2b``."""
    if isinstance(result, _Unproven):
        return result.cause
    if result.error_type == 'timeout':
        return _OUT_OF_TIME
    if result.error_type == 'incompatible_task' and result.output:
        return _MODE.sub(r'--mode \1', result.output)
    reason, _, _ = no_verdict_reason(result.error_type).partition('. ')
    return reason.removesuffix('.')


def printable(text: str) -> str:
    """*text* that a gym or its agent wrote, line by line as it is, but without the characters
    that would move a terminal's cursor."""
    return ''.join(c for c in text if c == '\n' or c.isprintable())


def shown(text: str, scrub: Scrub) -> str:
    """*text* that an agent wrote as a person may see it: :func:`printable`, and redacted by *scrub*
    both before and after that."""
    return scrub([printable(scrub([text])[0])])[0]


def quoted(said: str) -> str:
    """What somebody else *said*, whole, with a mark before each line: so a person sees where it
    ends among DeepGym's own words."""
    return '\n'.join(f'> {line}'.rstrip() for line in said.splitlines())


def first_line(said: str) -> str:
    """The first line of what an error *said*."""
    return next(iter(said.strip().splitlines()), '')


def error_line(said: str) -> str:
    """What an error *said* in its last line, as a traceback ends with the error itself."""
    return next(reversed(said.strip().splitlines()), '')


def short_why(result: RunResult) -> str:
    """:func:`why_unproven` for one line of a list. If the sandbox or its provider failed, such as
    one that refuses the key, or with an error DeepGym does not know, the first line of that says
    more."""
    said = first_line(result.output)
    if said and result.error_type == 'sandbox_error':
        return said
    if said and result.error_type == 'unknown_error':
        return f'Unexpected error: {said}'
    return why_unproven(result)


_SAY_MORE = frozenset({'provider_error', 'incompatible_task'})
"""More errors whose first line says more than the glossary: a provider or DeepGym wrote it."""


def why_unscored(result: RunResult) -> str:
    """:func:`short_why` for a trainer's log. It repeats no output but what a provider or DeepGym
    wrote: a verifier can put what the answer printed into the words of an error of its own."""
    if result.error_type in _SAY_MORE and (said := first_line(result.output)):
        return said
    return short_why(result)


def error_names(results: Iterable[RunResult]) -> str:
    """Name the errors that left some of *results* without a verdict, each once."""
    names = {result.error_type or 'verifier_error' for result in results if not result.has_verdict}
    return ', '.join(sorted(names))
