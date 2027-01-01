"""Grade and trace a single model reply through the normal DeepGym runner.

The reply answers :func:`single_turn_prompt`, the prompt the single-turn harness sends.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from deepgym.adversarial import loaded_names, public_names
from deepgym.agents.base import TokenPrices
from deepgym.agents.completion import Reply, unanswered_result
from deepgym.agents.providers import response_usage, stream_cut
from deepgym.harbor import HarborEnvironment
from deepgym.integrations.verl import extract_code
from deepgym.json_reading import whole_json
from deepgym.models import Action, Environment, HarborConditions, Observation, RunResult
from deepgym.sandbox import error_result
from deepgym.traces import Provenance, Trace, TraceMessage, TraceStep, redact_trace
from deepgym.traces.schema import json_text

if TYPE_CHECKING:
    from deepgym.core import DeepGym

logger = logging.getLogger(__name__)


def single_turn_prompt(env: Environment) -> str:
    """Return what the single-turn harness asks: *env*'s task, then which code is graded.

    The added sentence states the rule :func:`~deepgym.integrations.verl.extract_code`
    applies, naming the functions and classes *env*'s verifier calls on the solution, less
    any that start with ``_`` (:func:`~deepgym.adversarial.public_names`). It does not say
    that a block without a diff can follow a patch.
    """
    names = [f'`{name}`' for name in public_names(loaded_names(env))]
    if len(names) > 1:
        defining = (
            f' that defines {" and ".join(names)}, else its last that defines one of them, '
            'else its last fenced code block'
        )
    elif names:
        defining = f' that defines {names[0]}, or its last fenced code block if none does'
    else:
        defining = ''
    return (
        f'{env.task.rstrip()}\n\nYour reply is graded on its last fenced code block{defining}, '
        'or all of it if it has no fenced code block.'
    )


def _grade_reply(
    dg: DeepGym, env: Environment, answer: Reply, solution: str
) -> tuple[RunResult, bool]:
    """Grade a whole answer's solution; any other reply fails or has no verdict ungraded.

    A grading run that raises has no verdict (see :func:`error_result`), as in
    ``run_batch``, so the reply is still traced. The flag says that it raised.
    """
    if answer.termination != 'completed':
        return unanswered_result(answer), False
    try:
        return dg.run(env, solution), False
    except Exception as exc:  # noqa: BLE001 - recorded on the result as its error type
        return error_result(exc), True


def grade_and_trace(
    dg: DeepGym,
    env: Environment,
    provenance: Provenance,
    answer: Reply,
    provider: Literal['anthropic', 'openai'],
    prices: TokenPrices | None = None,
    *,
    prompt: str | None = None,
) -> tuple[Trace, RunResult]:
    """Grade one single-turn reply and return the trace of the attempt, with its grade.

    The trace has no step when no reply came back, else one step, applied only when the
    reply was whole and its solution graded (see :func:`_grade_reply`). The step is stamped
    when grading begins, or once the reply is in hand when it is not graded, as ``dg.trace``
    stamps a step when its action begins, and it lasts as long as the grading run reports.

    Args:
        dg: Client that grades the solution.
        env: The environment the reply answers.
        provenance: The attempt's provenance, taken before the model was asked.
        answer: The model's reply.
        provider: The provider whose usage format the reply's response has.
        prices: The model's rates, which give the step the cost of its usage.
        prompt: The exact request when the caller adds instructions to the task.

    Returns:
        The trace, redacted as a trace file is (see :func:`redact_trace`), and its
        ``result``, the grade, whole.
    """
    graded = answer.termination == 'completed'
    solution = extract_code(answer.text, env) if graded else ''
    began = datetime.now(timezone.utc)
    grade, raised = _grade_reply(dg, env, answer, solution)
    if isinstance(env, HarborEnvironment) and grade.metrics and 'process_context' in grade.metrics:
        provenance = provenance.model_copy(
            update={'harbor': HarborConditions.model_validate(grade.metrics)}
        )
    usage = response_usage(answer.response, provider)
    steps = ()
    if answer.response:
        messages = (
            TraceMessage(role='user', content=env.task if prompt is None else prompt),
            TraceMessage(role='assistant', content=json_text(whole_json(answer.response))),
        )
        step = TraceStep(
            index=1,
            action=Action(action_type='code', content=solution),
            messages=messages,
            observation=Observation(content='', step=1, done=True) if graded else None,
            applied=graded,
            error=answer.error,
            timestamp=began,
            duration_ms=grade.execution_time_ms,
            usage=usage,
            cost_usd=prices.estimate(usage).usd if prices and usage else None,
        )
        steps = (step,)
    trace = Trace(
        trace_id=uuid4().hex,
        task=env.task,
        provenance=provenance,
        initial_observation=Observation(content='', step=0),
        steps=steps,
        result=grade,
        error=answer.error,
        usage_complete=usage is not None and not stream_cut(answer.response),
        finished_at=datetime.now(timezone.utc),
    )
    trace = redact_trace(trace)
    if raised:  # in the trace's words: they hide what the reply showed
        logger.warning('Grading %s failed: %s', env.name, trace.result.output)
    return trace, grade
