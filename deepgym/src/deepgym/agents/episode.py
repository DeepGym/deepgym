"""One provider loop's run: its session, accounting and model messages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from deepgym.agents.base import (
    AgentResult,
    Budget,
    BudgetExceeded,
    BudgetTracker,
    TerminationReason,
    apply_action,
)
from deepgym.models import Action, Observation
from deepgym.session import Session
from deepgym.traces.capture import TracedSession
from deepgym.traces.schema import TraceMessage, json_text


class Episode:
    """One run's session, accounting and model messages.

    Every message goes to the result. Under a TracedSession the messages not yet on a step,
    and the usage of the responses among them, also go with the next action, so each step
    carries the messages that produced it; those no action followed are recorded when the
    run ends (see :meth:`record_unattached`).

    Args:
        session: The episode's session.
        budget: The agent's limits.
        system: The system prompt sent with every request.
        prompt: The task as the first user message says it.
    """

    def __init__(self, session: Session, budget: Budget, system: str, prompt: str) -> None:
        self.session = session
        self.tracker = BudgetTracker(budget)
        self.messages = [
            TraceMessage(role='system', content=system),
            TraceMessage(role='user', content=prompt),
        ]
        self._sent = 0

    def say(self, role: Literal['user', 'assistant', 'tool'], content: str | Mapping) -> None:
        """Record a message: text as it is, a provider payload as its full JSON."""
        text = content if isinstance(content, str) else json_text(content)
        self.messages.append(TraceMessage(role=role, content=text))

    def act(self, action: Action) -> Observation:
        """Apply *action* within budget, with the messages since the last recorded step.

        A wait longer than the time left ends the run at the time budget instead. A step
        the trace refuses before recording it takes none of the messages, nor their usage
        (see :func:`apply_action`): they stay for the next step, or the end of the run.
        """
        self.tracker.check()
        if self.session.done:
            raise BudgetExceeded('session_done')
        if action.action_type == 'wait' and action.amount > self.tracker.remaining_seconds:
            raise BudgetExceeded('time_budget')
        session, sent = self.session, len(self.messages)
        steps = session.step_count if isinstance(session, TracedSession) else None
        try:
            result = apply_action(session, action, self.tracker, self.messages[self._sent : sent])
        finally:
            if steps is None or session.step_count > steps:
                self._sent = sent
        self.tracker.check()
        return result.observation

    def record_unattached(self) -> None:
        """Record, under a TracedSession, what no step took: the usage (see
        :meth:`BudgetTracker.record_unattached`) and the messages since the last step,
        such as a closing answer or a response that failed. Idempotent: what it records
        is released, so :meth:`result` and an agent's ``finally`` can both call it."""
        new, self._sent = self.messages[self._sent :], len(self.messages)
        self.tracker.record_unattached(self.session, new)

    def result(
        self, reason: TerminationReason, final_text: str = '', error: str | None = None
    ) -> AgentResult:
        """Snapshot accounting, the trajectory and every message, without grading."""
        self.record_unattached()
        result = self.tracker.result(self.session, reason, final_text, error)
        return result.model_copy(update={'messages': tuple(self.messages)})
