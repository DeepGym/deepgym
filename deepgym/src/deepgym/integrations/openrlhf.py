"""OpenRLHF reward server integration.

OpenRLHF supports 'verifiable rewards' (function-based rewards) natively.
This module provides a reward server router that OpenRLHF can call for scores.

Usage (custom app)::

    from fastapi import FastAPI
    from deepgym.core import DeepGym
    from deepgym.integrations.openrlhf import create_openrlhf_router
    from deepgym.registry import load_environment

    app = FastAPI()
    env = load_environment('local/my_gym')  # a gym folder registered with deepgym register
    dg = DeepGym(mode='local')
    app.include_router(create_openrlhf_router(env, dg, infra_failure_score='nan'))

    # Run with: uvicorn app:app --port 8000
    # Train with: --remote_rm_url http://localhost:8000/reward/score \
    #   --algo.dynamic_filtering_enable

The code :func:`~deepgym.integrations.verl.extract_code` picks from each response is what
runs, as in the verl and TRL adapters.

OpenRLHF trains on the ``rewards`` the response carries and can't skip a sample. A
failed request doesn't help either: OpenRLHF retries it, then the rollout has no reward
and the training step fails, so a policy that breaks its runs could stop training. The
only way OpenRLHF drops samples is ``--algo.dynamic_filtering_enable``, which drops a
prompt's whole group when the mean of its scores falls outside
``--algo.dynamic_filtering_range``; a NaN always does.

So the endpoint never fails a request over a run. A judged run gets its score, and the
model's own failures (a solution that crashed, hung or broke its sandbox) are judged 0s.
A run the sandbox provider or the network failed (see
:func:`~deepgym.exceptions.is_infrastructure_failure`) is graded once more after a short
pause; any other run without a verdict (a verifier that failed before judging, say) is
never run again. Every run, first or repeated, takes one of the router's
``max_parallel`` slots, and no request waits past 150 s, inside the 180 s OpenRLHF gives
it. A first run still going then gets its score if it is graded and only cleans up. It
scores 0 if the model's code had at least 130 s of the 150 to itself (a NaN would let slow
code dodge its 0): the time since the command that runs it started, less what making
fresh sandboxes took since (see :class:`~deepgym.answer_clock.AnswerClock`). A sample left
without a verdict otherwise, because its grading failed, never started or lost its time to
something else, or because its query doesn't contain its prompt, is rewarded the router's
``infra_failure_score``, never a score from a run that wasn't graded. The router has no
default for it, so the choice is made when it's set up, where no policy can reach it:

- ``'nan'`` (recommended): NaN, so dynamic filtering drops the sample's group. It needs
  ``--algo.dynamic_filtering_enable``: without it OpenRLHF trains on the NaN and the run
  breaks.
- ``'zero'``: 0.0, so OpenRLHF trains on DeepGym's failure as a failed answer, an
  accepted leak.

Either way the sample is logged as a warning with its error type and counted toward the
masked-rate warning (:class:`~deepgym.integrations.reward.MaskedRate`).

Note: This router is NOT automatically mounted by ``deepgym serve``.
Create a custom FastAPI app to use it.

Sources:
    - https://github.com/OpenRLHF/OpenRLHF, 0.11.2 (openrlhf/utils/agent.py:
      SingleTurnAgentExecutor; openrlhf/trainer/ppo_utils/samples_generator.py and
      experience_maker.py)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
import time
from collections.abc import Mapping
from typing import Annotated, Literal, NamedTuple

try:
    from fastapi import APIRouter, Response
except ImportError as _exc:
    raise ImportError(
        'FastAPI is required for the OpenRLHF integration. '
        'Install with: pip install "deepgym[server]"'
    ) from _exc
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from deepgym.answer_clock import AnswerClock, clocked
from deepgym.core import DeepGym
from deepgym.error_text import error_text
from deepgym.exceptions import VerifierError, error_type_for, is_infrastructure_failure
from deepgym.integrations.reward import MaskedRate
from deepgym.integrations.verl import extract_code
from deepgym.json_reading import whole_text
from deepgym.models import Environment, RunResult
from deepgym.qa.evidence import first_line, why_unscored
from deepgym.sandbox import build_run_result, error_result

logger = logging.getLogger(__name__)

PROMPT_MISMATCH = 'prompt_mismatch'
"""error_type of a query whose prompt couldn't be found: rather than risk scoring prompt
text, such as a fenced example in the prompt, it gets the router's infra_failure_score."""

DEADLINE_EXCEEDED = 'deadline_exceeded'
"""error_type of a sample not graded by its request's deadline. If the model's code had all of that
time to itself but 20 s, it scores 0. If not, as when the run still waited for its sandbox or had
not begun, it gets the router's infra_failure_score."""


class _Ungraded(NamedTuple):
    """A sample without a result."""

    error_type: str
    why: str
    """The same in one line for a log."""


_MISMATCHED = _Ungraded(
    error_type=PROMPT_MISMATCH,
    why="The query doesn't contain its prompt, so its response can't be told from it",
)
_LATE = _Ungraded(
    error_type=DEADLINE_EXCEEDED,
    why="Not graded before the request's deadline, for example because no sandbox was free",
)

_RETRY_DELAY_S = 1.0
"""Pause before the one re-run of a provider or network failure."""
_REQUEST_BUDGET_S = 150.0
"""Most time a request may take, inside the 180 s OpenRLHF gives each attempt."""

MAX_TEXT_CHARS = 2_000_000
"""Longest query, prompt or output accepted (about 500k tokens); longer ones get a 422."""
MAX_BATCH = 1024
"""Most samples in one request."""
MAX_REQUEST_CHARS = 64_000_000
"""Most characters in one request, over every query, prompt and output."""

_TAIL = 256
"""Characters at the end of a prompt that locate the response when its front was cut."""

_Text = Annotated[str, Field(max_length=MAX_TEXT_CHARS), BeforeValidator(whole_text)]
"""A text of a request. Half a character in it is replaced before its length is checked, which
would refuse the whole request for it."""


def _response(query: str, prompt: str) -> str | None:
    """Return the response part of *query*, or None if its prompt can't be located.

    The query is the prompt and the response decoded together, so it normally starts
    with the prompt. When the prompt is too long, OpenRLHF drops tokens from its front
    and keeps its end, so the response starts after the last occurrence of the prompt's
    final ``_TAIL`` characters. That never takes in prompt text; a response that repeats
    those characters only loses what comes before the repeat. Linear time: a prefix
    check and one ``rfind`` of a bounded needle.
    """
    if query.startswith(prompt):
        return query[len(prompt) :]
    tail = prompt[-_TAIL:]
    end = query.rfind(tail)
    return None if end == -1 else query[end + len(tail) :]


class OpenRLHFRewardRequest(BaseModel):
    """Reward request in either shape OpenRLHF clients send.

    OpenRLHF's agent client sends ``query`` (each prompt and its response decoded
    together, special tokens included), ``prompts`` and ``labels`` (unused here).
    Older clients send ``outputs``, the responses alone. Bodies are untrusted, so sizes
    are capped (``MAX_TEXT_CHARS``, ``MAX_BATCH``, ``MAX_REQUEST_CHARS``).
    """

    prompts: list[_Text] = Field(max_length=MAX_BATCH)
    query: list[_Text] | None = Field(default=None, max_length=MAX_BATCH)
    outputs: list[_Text] | None = Field(default=None, max_length=MAX_BATCH)

    @model_validator(mode='after')
    def check_responses(self) -> OpenRLHFRewardRequest:
        """Require ``query`` or ``outputs``, one prompt per query, and a bounded total size."""
        if self.outputs is None and self.query is None:
            raise ValueError('send query (prompt + response, as OpenRLHF does) or outputs')
        if self.outputs is None and len(self.query) != len(self.prompts):
            raise ValueError('query and prompts must have the same length')
        texts = (*self.prompts, *(self.query or ()), *(self.outputs or ()))
        if sum(map(len, texts)) > MAX_REQUEST_CHARS:
            raise ValueError(f'request should have at most {MAX_REQUEST_CHARS} characters')
        return self

    @property
    def responses(self) -> list[str | None]:
        """Each sample's response: ``outputs``, or each query after its prompt.

        None where a query's prompt can't be found (see :func:`_response`).
        """
        if self.outputs is not None:
            return list(self.outputs)
        return [_response(query, prompt) for query, prompt in zip(self.query, self.prompts)]


class OpenRLHFRewardResponse(BaseModel):
    """Response format compatible with OpenRLHF's reward API.

    OpenRLHF reads ``rewards``. ``error_types`` names, per sample, a judged failure that is
    the model's own (such as ``invalid_patch``), or why it got no verdict, in which case its
    reward is the router's ``infra_failure_score``; None for a clean verdict.
    """

    # A NaN reward goes out as the JSON constant NaN, which OpenRLHF's parser reads.
    model_config = ConfigDict(ser_json_inf_nan='constants')

    rewards: list[float]
    error_types: list[str | None] = Field(default_factory=list)


def _grade(
    dg: DeepGym, env: Environment, code: str, deadline: float, clock: AnswerClock
) -> RunResult | _Ungraded:
    """Grade *code* in one of the router's slots, on *clock*, as it stands at *deadline*.

    Its outcome turns on when the run started and ended, never on when the request reads it.
    A run the provider or the network failed (see
    :func:`~deepgym.exceptions.is_infrastructure_failure`), or one whose slot came after
    *deadline* (``time.monotonic``), which then doesn't start, comes back as :class:`_Ungraded`:
    there is no score to give, but a second grading may give one. A run that raised for any
    other reason comes back as a result without a verdict, and is never graded again; one
    that ended after *deadline* comes back as :func:`_unfinished`.
    """
    if time.monotonic() >= deadline:
        return _LATE
    outcome: RunResult | _Ungraded
    try:
        with clocked(clock):
            outcome = dg.run(env, code)
    # A provider SDK that runs its own event loop can raise asyncio's CancelledError, which
    # isn't an Exception. Caught here, no error reaches the request or its asyncio futures.
    except (Exception, asyncio.CancelledError) as exc:
        if is_infrastructure_failure(exc):
            logger.warning('OpenRLHF: the provider or network failed a run: %s', error_text(exc))
            outcome = _Ungraded(error_type=error_type_for(exc), why=first_line(error_text(exc)))
        else:
            outcome = error_result(exc)
    return _unfinished(clock, deadline) if time.monotonic() > deadline else outcome


def _unfinished(clock: AnswerClock, deadline: float) -> RunResult | _Ungraded:
    """Return the outcome of a run still going at its request's *deadline*: its grade, if by its
    *clock* that was there and only the clean-up still went; a result without a verdict, which
    scores 0, if the model's code may be why (see
    :meth:`~deepgym.answer_clock.AnswerClock.may_be_why`); else :data:`_LATE`."""
    if graded := clock.grade(deadline):
        if isinstance(graded, RunResult):
            return graded
        try:
            return build_run_result(graded.verifier_result, 0.0, '', exit_code=graded.exit_code)
        except VerifierError as exc:
            return error_result(exc)
    if not clock.may_be_why(deadline, _REQUEST_BUDGET_S):
        return _LATE
    unfinished = error_result(TimeoutError('still running at the request deadline'))
    return unfinished.model_copy(update={'error_type': DEADLINE_EXCEEDED})


def _why(outcome: RunResult | _Ungraded) -> str:
    """Why the *outcome* of a run got no verdict, for the masked-rate warning."""
    return outcome.why if isinstance(outcome, _Ungraded) else why_unscored(outcome)


async def _settle(
    runs: Mapping[int, tuple[concurrent.futures.Future[RunResult | _Ungraded], AnswerClock]],
    deadline: float,
) -> dict[int, RunResult | _Ungraded]:
    """Wait for *runs*, each with its clock, until *deadline* (``time.monotonic``), then return
    each one's outcome.

    The wait is on the event loop, so a request holds no thread while it's graded. When it
    ends, at the deadline or because the request was cancelled, a run still waiting for a
    slot never starts, and one still going keeps its slot until it ends (see
    :func:`_unfinished`).
    """
    try:
        if runs:
            waits = [asyncio.wrap_future(run) for run, _ in runs.values()]
            await asyncio.wait(waits, timeout=max(0.0, deadline - time.monotonic()))
    finally:
        for run, _ in runs.values():
            run.cancel()
    return {
        i: run.result() if run.done() and not run.cancelled() else _unfinished(clock, deadline)
        for i, (run, clock) in runs.items()
    }


def create_openrlhf_router(
    env: Environment,
    dg: DeepGym,
    *,
    infra_failure_score: Literal['zero', 'nan'] | None = None,
    max_parallel: int = 32,
) -> APIRouter:
    """Create a FastAPI router compatible with OpenRLHF's reward server protocol.

    OpenRLHF sends one request per rollout, concurrently. Each run goes to one of the
    router's ``max_parallel`` threads, and a request waits for its runs on the event loop,
    holding no thread, so its 150 s start when it arrives and a slow verification never
    holds up the other requests.

    Args:
        env: The environment every response is scored with.
        dg: The DeepGym client that scores them.
        infra_failure_score: Required. The reward of a sample DeepGym couldn't grade,
            one without a verdict: ``'nan'`` (recommended, with OpenRLHF's dynamic
            filtering) or ``'zero'`` (see the module docstring).
        max_parallel: Most runs going at once across every request, first gradings and
            second ones alike.

    Raises:
        ValueError: If *infra_failure_score* isn't ``'nan'`` or ``'zero'``.
    """
    if infra_failure_score not in ('nan', 'zero'):
        raise ValueError(
            "Choose infra_failure_score, the reward of a sample DeepGym couldn't grade, one "
            "without a verdict (OpenRLHF can't skip a sample): 'nan' "
            '(recommended) drops its prompt group, and needs --algo.dynamic_filtering_enable, '
            "without which the NaN breaks training; 'zero' trains on it as a failed answer, "
            'an accepted leak that is logged and counted toward the masked-rate warning.'
        )
    router = APIRouter(prefix='/reward')
    slots = concurrent.futures.ThreadPoolExecutor(max_parallel, 'deepgym-openrlhf')
    masked = MaskedRate('OpenRLHF reward server')
    # A client or gym class of the caller's own may change a grade, or go on after it.
    ours = all(type(each).__module__.startswith('deepgym.') for each in (dg, env))
    final = ours and 'run' not in vars(dg)
    fallback = 0.0 if infra_failure_score == 'zero' else math.nan

    @router.post('/score', response_model=OpenRLHFRewardResponse)
    async def score(request: OpenRLHFRewardRequest) -> Response:
        """Score a batch of model responses and return a reward for every one."""
        deadline = time.monotonic() + _REQUEST_BUDGET_S
        responses = request.responses
        codes = {i: extract_code(r, env) for i, r in enumerate(responses) if r is not None}

        def start(i: int) -> tuple[concurrent.futures.Future[RunResult | _Ungraded], AnswerClock]:
            clock = AnswerClock(final, deadline)
            return slots.submit(_grade, dg, env, codes[i], deadline, clock), clock

        outcomes = await _settle({i: start(i) for i in codes}, deadline)
        # A provider or network failure is graded once more, in the same slots and time.
        retry = [i for i, o in outcomes.items() if isinstance(o, _Ungraded) and o != _LATE]
        if retry and time.monotonic() + _RETRY_DELAY_S < deadline:
            await asyncio.sleep(_RETRY_DELAY_S)
            for i, outcome in (await _settle({i: start(i) for i in retry}, deadline)).items():
                if isinstance(outcome, RunResult) and outcome.has_verdict:
                    outcomes[i] = outcome
        rewards: list[float] = []
        error_types: list[str | None] = []
        for i in range(len(responses)):
            outcome = outcomes.get(i, _MISMATCHED)
            error_type = outcome.error_type
            judged = isinstance(outcome, RunResult) and outcome.has_verdict
            # The model's code may be why the run still went at the deadline.
            unfinished = isinstance(outcome, RunResult) and error_type == DEADLINE_EXCEEDED
            response = responses[i]
            masked.record(
                masked=not (judged or unfinished),
                length=len(response) if response is not None else None,
                why='' if judged or unfinished else _why(outcome),
            )
            reward = outcome.score if judged else 0.0 if unfinished else fallback
            if not judged:
                logger.warning('OpenRLHF: no verdict (%s); rewarded %s', error_type, reward)
            rewards.append(reward)
            error_types.append(error_type)
        body = OpenRLHFRewardResponse(rewards=rewards, error_types=error_types)
        # FastAPI's own rendering writes a NaN as null, or refuses it, by version.
        return Response(body.model_dump_json(), media_type='application/json')

    return router
