"""verl multi-turn integration backed by a live DeepGym session.

verl's ToolAgentLoop calls create -> execute -> release around *every* tool call,
so a tool alone can't keep one sandbox for a whole rollout. DeepGymAgentLoop
fixes that: it gives each rollout an episode key, DeepGymSessionTool keeps one
session per episode across calls, and when the rollout ends the loop runs the
final verifier, sets ``reward_score``, and deletes the sandbox. The first tool
call starts the episode. In a shell environment it then applies its action. On a
desktop it returns the starting screen instead (the model can't see it before
then), so prompts should tell the model to begin with a screenshot.

verl turns a tool's exception into tool-error text and the rollout goes on
(``ToolAgentLoop._call_tool``), so a sandbox that fails to start, or a provider that
fails mid-action, would otherwise end the rollout with a final verifier judging a state
the model never got to shape. The tool remembers such a failure instead, and the rollout
gets no verdict: like :mod:`deepgym.integrations.verl_mask`, the loop keeps it out of
training (see :func:`~deepgym.integrations.verl_mask.exclude_unscored`) and logs
``error`` 1.0 in ``reward_extra_info``. The session's rule decides which failures those
are (see :func:`~deepgym.session.failure_result`): a sandbox that fails to start, and
failures of an action, the step verifier or the final verifier that are ours for certain
(a provider, network or auth failure, a provider lifetime that ran out, a verifier that
couldn't run or timed out before it read the policy's output), unless the policy used
the sandbox up (filled its disk, or stalled until its lifetime ran out).

Everything else is scored. An invalid or disallowed action comes back to the model as
text. With ``end_on_invalid_action``, the first rejection ends the rollout with zero reward.
Any other failed action, or failed step (a sandbox the policy killed, a write that
failed in it), comes back as tool-error text and ends the episode (see
:meth:`deepgym.session.Session.step`) with a 0, ``error_type`` ``policy_sandbox_failure``,
as does a sandbox that dies under the final verifier. Such a 0 has ``sandbox_failure`` 1.0 in
``reward_extra_info``, and the log names its error. A verifier that times out after
reading the policy's output scores 0 with ``solution_timeout``. A rollout where the model
never called the tool scores 0.0. With ``reward: passed`` the reward is 1.0 when the
final verifier passes and 0.0 otherwise, so partial credit (a stub that passes some
tests) earns nothing; ``reward_extra_info`` keeps the verifier's own score.
The share of rollouts kept out is watched (:class:`~deepgym.integrations.reward.MaskedRate`).

Agent loop config (``actor_rollout_ref.rollout.agent.agent_loop_config_path``)::

    - name: deepgym_agent
      _target_: deepgym.integrations.verl_tool.DeepGymAgentLoop

Tool config (``actor_rollout_ref.rollout.multi_turn.tool_config_path``)::

    tools:
      - class_name: deepgym.integrations.verl_tool.DeepGymSessionTool
        config:
          type: native
          environment: signup_form   # default; override per sample below
          mode: daytona             # default; 'local' runs model commands on this host

Dataset rows set ``agent_name: deepgym_agent`` and, optionally::

    extra_info:
      tools_kwargs:
        computer:
          create_kwargs: {environment: todo_list, variant: 3}

Written against verl 0.9.1. The tests drive it through a stand-in for verl's loop; it
was also run on Daytona sandboxes through verl 0.9.1's own ``ToolAgentLoop._call_tool``.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal
from uuid import uuid4

from pydantic import ValidationError
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.base_tool import BaseTool, OpenAIFunctionToolSchema, ToolResponse

from deepgym.core import DeepGym
from deepgym.error_text import error_text
from deepgym.exceptions import ActionError, DeepGymError, SandboxError
from deepgym.integrations.reward import MaskedRate
from deepgym.integrations.verl import log_sandbox_failures, reward_metrics
from deepgym.integrations.verl_mask import exclude_unscored
from deepgym.json_reading import read_json
from deepgym.models import Action, ActionType, MultiTurnEnvironment, Observation, RunResult
from deepgym.process_groups import Runs, runs_here
from deepgym.qa.evidence import why_unscored
from deepgym.registry import load_environment
from deepgym.sandbox import error_result
from deepgym.session import Session, failure_result
from deepgym.session_env import as_session_env
from deepgym.who_waits import ASYNCIO, when_free

logger = logging.getLogger(__name__)

_MASKED = MaskedRate('verl deepgym_agent')

_STARTED_NOTE = (
    'Episode started. Your action was not applied; this is the starting screen. '
    'Repeat the action if it is still needed.'
)
_FAILED_NOTE = 'The environment failed, so this episode will not be scored.'
_OVER_NOTE = 'The episode is over.'


@dataclass
class _Rejections:
    """Shared by this rollout's parallel tool calls, private to its asyncio context."""

    end_on_invalid_action: bool
    count: int = 0
    outage: bool = False
    opened: bool = False
    """Whether one of its tools has asked for a sandbox."""

    @property
    def stopped(self) -> bool:
        return self.end_on_invalid_action and self.count > 0


_REJECTIONS: ContextVar[_Rejections | None] = ContextVar('deepgym_rejections', default=None)


def _reject(reason: str) -> tuple[ToolResponse, float, dict]:
    """Count one rejected tool call and show its reason to the model."""
    rejections = _REJECTIONS.get()
    if rejections is not None:
        rejections.count += 1
    return ToolResponse(text=reason), 0.0, {}


_COORD = {'type': 'integer', 'description': 'Screenshot pixel coordinate.'}

TOOL_SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'computer',
        'description': (
            'Act in the environment. GUI actions use screenshot pixel coordinates. '
            'Call with action_type "done" when the task is complete.'
        ),
        'parameters': {
            'type': 'object',
            'properties': {
                'action_type': {
                    'type': 'string',
                    'enum': sorted(ActionType.__args__),  # type: ignore[attr-defined]
                    'description': 'What to do.',
                },
                'content': {
                    'type': 'string',
                    'description': 'Code, shell command, file contents, text to type, key '
                    'chord like "ctrl+s", or scroll direction up/down/left/right.',
                },
                'x': _COORD,
                'y': _COORD,
                'to_x': _COORD,
                'to_y': _COORD,
                'path': {'type': 'string', 'description': 'Relative path for write_file.'},
                'amount': {'type': 'integer', 'description': 'Scroll clicks or wait seconds.'},
            },
            'required': ['action_type'],
        },
    },
}


class DeepGymSessionTool(BaseTool):
    """Expose a DeepGym environment to verl as one stateful tool, one session per episode."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None) -> None:
        super().__init__(config, tool_schema or OpenAIFunctionToolSchema(**TOOL_SCHEMA))
        self._dg = DeepGym(mode=config.get('mode') or 'daytona')  # an empty `mode:` is None
        self._episode_of: dict[str, str] = {}
        self._specs: dict[str, tuple[str, int]] = {}
        self._envs: dict[str, MultiTurnEnvironment] = {}
        self._sessions: dict[str, Session] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._failed: dict[str, RunResult] = {}

    @cached_property
    def _opens(self) -> ThreadPoolExecutor:
        """The threads that open sandboxes. One that waits here for a place at E2B leaves asyncio's
        own threads to the steps of those that have one. A tool can be copied until it opens one."""
        return ThreadPoolExecutor(thread_name_prefix='deepgym-opens')

    async def create(
        self, instance_id: str | None = None, **kwargs: Any
    ) -> tuple[str, ToolResponse]:
        """Bind this tool call to its rollout's episode; the sandbox opens on first execute.

        Raises:
            DeepGymError: If no episode key was passed (the loop isn't DeepGymAgentLoop).
        """
        instance_id = instance_id or uuid4().hex
        create_kwargs = kwargs.get('create_kwargs') or {}
        episode = create_kwargs.get('episode')
        if episode is None:
            raise DeepGymError(
                "DeepGymSessionTool needs agent_name 'deepgym_agent' "
                'so one sandbox spans the whole rollout'
            )
        self._episode_of[instance_id] = episode
        # Parquet rows carry missing keys as None, so fall back on falsy, not only absent.
        self._specs.setdefault(
            episode,
            (
                create_kwargs.get('environment') or self.config['environment'],
                int(create_kwargs.get('variant') or 0),
            ),
        )
        return instance_id, ToolResponse()

    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        """Apply one action. Bad calls come back as text so the model can correct itself.

        The first call opens the episode's sandbox. On a desktop it returns the starting
        screen without acting; elsewhere it acts, and the response starts with whatever
        the session's setup printed.

        Raises:
            Exception: Whatever starting the sandbox, or applying a valid action, raised.
                verl shows it to the model as tool-error text. A failed start, or a failure
                the policy isn't to blame for (see :func:`~deepgym.session.failure_result`),
                marks the episode failed: it gets no verdict and takes no more actions. The
                session ends the episode on any failure, and one the policy is to blame for
                scores 0.
        """
        episode = self._episode_of[instance_id]
        rejections = _REJECTIONS.get()
        strict = rejections is not None and rejections.end_on_invalid_action
        if rejections and rejections.stopped:
            return ToolResponse(text=_OVER_NOTE), 0.0, {}
        if episode in self._failed and not strict:
            return ToolResponse(text=_FAILED_NOTE), 0.0, {}
        session = self._sessions.get(episode)
        if session and session.done and not (strict and session.failed_result is not None):
            return ToolResponse(text=_OVER_NOTE), 0.0, {}
        try:
            action = Action.model_validate(parameters)
        except ValidationError as exc:
            rejected = _reject(f'Invalid action: {exc.errors()[0]["msg"]}')
            if strict or session is not None:
                return rejected
            action = None  # The lenient bootstrap still returns the starting screen.
        else:
            if strict and 'action_type' not in action.model_fields_set:
                return _reject('Invalid action: action_type is required')
        try:
            if episode not in self._envs:
                name, variant = self._specs[episode]
                self._envs[episode] = as_session_env(load_environment(name, variant=variant))
            env = self._envs[episode]
        except Exception as exc:
            self._failed[episode] = _no_verdict(exc)
            raise
        first = action.action_type if action is not None else None
        bootstrap_screenshot = not strict and session is None and first == 'screenshot'
        if (
            first
            and not bootstrap_screenshot
            and (first not in env.allowed_actions or first == 'cli')
        ):
            rejected = _reject(
                f'Action {first!r} not allowed here. Allowed: {sorted(env.allowed_actions)}'
            )
            if strict or session is not None:
                return rejected
            action = None
        # All calls in this turn can validate while their sibling waits on a provider.
        # Serialize only sandbox operations and recheck what earlier calls settled.
        async with self._locks.setdefault(episode, asyncio.Lock()):
            session = self._sessions.get(episode)
            if rejections and rejections.stopped:
                return ToolResponse(text=_OVER_NOTE), 0.0, {}
            if episode in self._failed:
                return ToolResponse(text=_FAILED_NOTE), 0.0, {}
            if session and session.done:
                return ToolResponse(text=_OVER_NOTE), 0.0, {}
            setup_output = ''
            if session is None:
                try:
                    obs = await self._open(episode, env)
                except Exception as exc:
                    self._failed[episode] = _no_verdict(exc)
                    raise
                if action is None or first == 'screenshot' or env.desktop:
                    note = '' if first == 'screenshot' else _STARTED_NOTE
                    return _to_response(obs, note), 0.0, {}
                session, setup_output = self._sessions[episode], obs.content
            if action is None:
                return rejected
            try:
                obs, reward, done = await asyncio.to_thread(session.step, action)
            except ActionError as exc:
                return _reject(str(exc))
            except Exception as exc:
                # A failed step ends the episode and fixes its result (see Session.step).
                fixed = session.failed_result
                if fixed is not None and not fixed.has_verdict:
                    self._failed[episode] = _no_verdict(exc)
                raise
            return _to_response(obs, setup_output), reward, {'done': done}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        """Unbind the tool call; the episode's session lives on until finish()."""
        self._episode_of.pop(instance_id, None)

    async def finish(self, episode: str, *, score: bool) -> RunResult | None:
        """Score (if asked) and delete the episode's sandbox.

        Returns:
            The final verifier's result (a 0 with ``policy_sandbox_failure`` if its sandbox
            died, see :meth:`~deepgym.session.Session.score`); the result a failed step
            fixed; a result without a verdict if the sandbox failed to start, or the
            verifier couldn't give one (see :func:`~deepgym.session.failure_result`). None
            if the episode never started (the model made no tool call) or *score* is False.
        """
        self._specs.pop(episode, None)
        self._envs.pop(episode, None)
        self._locks.pop(episode, None)
        failed = self._failed.pop(episode, None)
        session = self._sessions.pop(episode, None)
        try:
            if not score:
                return None
            rejections = _REJECTIONS.get()
            if rejections and rejections.stopped:
                return RunResult(
                    score=0.0,
                    passed=False,
                    output='Rejected action ended the rollout.',
                    stderr='',
                    exit_code=0,
                    execution_time_ms=0.0,
                    sandbox_id=session.sandbox_id if session else '',
                )
            if failed is not None:
                return failed
            if session is None:
                return None
            return await asyncio.to_thread(session.score)
        except Exception as exc:
            result = failure_result(exc, session.sandbox_id)
            return result if result.has_verdict else _no_verdict(exc)
        finally:
            if session is not None:
                try:
                    await asyncio.to_thread(session.close)
                except SandboxError as exc:
                    # The episode was judged; keep its result and leave the leak visible.
                    said = error_text(exc)
                    logger.warning('Could not delete sandbox %s: %s', session.sandbox_id, said)

    async def _open(self, episode: str, env: MultiTurnEnvironment) -> Observation:
        """Create and start the episode's session; never lose it if we're cancelled meanwhile."""
        # In a context of its own, as with asyncio.to_thread.
        run, runs = copy_context().run, Runs()
        run(runs_here.set, runs)
        # Ten rollouts that have one sandbox each would wait for each other's.
        rollout = _REJECTIONS.get()
        waits = rollout is None or not rollout.opened
        if rollout is not None:
            rollout.opened = True
        opening = self._opens.submit(run, self._start, env, waits)
        try:
            session, obs = await asyncio.wrap_future(opening)
        except asyncio.CancelledError:
            runs.end()  # It waits for no place any more. Python would wait for its thread.
            opening.add_done_callback(_close_started)
            raise
        self._sessions[episode] = session
        return obs

    def _start(self, env: MultiTurnEnvironment, waits: bool) -> tuple[Session, Observation]:
        session = when_free(self._dg.session, env, player=ASYNCIO, waits=waits)
        try:
            return session, session.start()
        except BaseException:
            session.close()
            raise


@register('deepgym_agent')
class DeepGymAgentLoop(ToolAgentLoop):
    """ToolAgentLoop where each rollout keeps one DeepGym sandbox and is scored by its verifier."""

    def __init__(
        self,
        *args: Any,
        end_on_invalid_action: bool = False,
        reward: Literal['score', 'passed'] = 'score',
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(end_on_invalid_action, bool):
            raise ValueError('end_on_invalid_action must be a boolean')
        if reward not in ('score', 'passed'):
            raise ValueError("reward must be 'score' or 'passed'")
        self.end_on_invalid_action = end_on_invalid_action
        self.reward = reward

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        """Count calls verl rejects before the session tool receives an action."""
        rejections = _REJECTIONS.get()
        if rejections is not None:
            if rejections.stopped:
                return ToolResponse(text=_OVER_NOTE), 0.0, {}
            active = getattr(agent_data, '_active_tools', self.tools)
            if tool_call.name not in active:
                return _reject(
                    f'Unknown function {tool_call.name!r}. Available tools: {list(active)}'
                )
            try:
                read_json(tool_call.arguments)
            except (ValueError, TypeError) as exc:
                return _reject(f'Invalid JSON in arguments for {tool_call.name!r}: {exc}')
        return await super()._call_tool(tool_call, tools_kwargs, agent_data)

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """End generation after recording the rejected turn in verl's normal token mask."""
        rejections = _REJECTIONS.get()
        if rejections and rejections.outage:
            # A later turn cannot give an episode that already lost its verdict a judged 0.
            rejections.end_on_invalid_action = False
        state = await super()._handle_processing_tools_state(agent_data)
        return AgentState.TERMINATED if rejections and rejections.stopped else state

    async def run(self, sampling_params: dict[str, Any], **kwargs: Any) -> AgentLoopOutput:
        """Run the rollout with a fresh episode, then score and delete its sandbox.

        Raises:
            DeepGymError: If the episode got no verdict under verl's v1 trainer (see
                :func:`~deepgym.integrations.verl_mask.exclude_unscored`).
        """
        tools = [tool for tool in self.tools.values() if isinstance(tool, DeepGymSessionTool)]
        if not tools:
            return await super().run(sampling_params, **kwargs)
        episode = uuid4().hex
        tools_kwargs = dict(kwargs.get('tools_kwargs') or {})
        for tool in tools:
            entry = dict(tools_kwargs.get(tool.name) or {})
            entry['create_kwargs'] = {**(entry.get('create_kwargs') or {}), 'episode': episode}
            tools_kwargs[tool.name] = entry
        rejections = _Rejections(self.end_on_invalid_action)
        token = _REJECTIONS.set(rejections)
        try:
            try:
                output = await super().run(
                    sampling_params, **{**kwargs, 'tools_kwargs': tools_kwargs}
                )
            except BaseException:
                for tool in tools:
                    await tool.finish(episode, score=False)
                raise
            finished = [await tool.finish(episode, score=True) for tool in tools]
        finally:
            _REJECTIONS.reset(token)
        results = [result for result in finished if result is not None]
        failed = [result for result in results if not result.has_verdict]
        # verl returns the original prompt IDs even if an outage cut the episode short.
        why = why_unscored(failed[0]) if failed else ''
        _MASKED.record(masked=bool(failed), length=len(output.prompt_ids), why=why)
        score = sum((result.score for result in results), 0.0)
        passed = bool(results) and all(result.passed for result in results)
        output.reward_score = float(passed) if self.reward == 'passed' else score
        output.extra_fields['reward_extra_info'] = reward_metrics(
            score,
            passed,
            error=bool(failed),
            sandbox_failure=log_sandbox_failures(results),
            invalid_actions=rejections.count,
        )
        if failed:
            exclude_unscored(output, self.config, f'{failed[0].error_type}: {failed[0].output}')
        return output


def _no_verdict(exc: Exception) -> RunResult:
    """Log *exc*, raised while starting, acting in or scoring an episode, as its lack of verdict."""
    rejections = _REJECTIONS.get()
    if rejections is not None:
        rejections.outage = True
    logger.warning('DeepGym episode got no verdict: %s: %s', type(exc).__name__, error_text(exc))
    return error_result(exc)


def _close_started(opening: Future) -> None:
    """Close a session whose start finished after its caller was cancelled."""
    if opening.cancelled() or opening.exception() is not None:
        return
    session, _ = opening.result()
    threading.Thread(target=session.close, daemon=True).start()


def _to_response(obs: Observation, note: str = '') -> ToolResponse:
    """Convert an observation to a verl ToolResponse, decoding any screenshot."""
    text = '\n'.join(part for part in (note, obs.content) if part) or None
    if obs.screenshot is None:
        return ToolResponse(text=text or '(no output)')
    from PIL import Image
    from verl.utils.dataset.vision_utils import process_image

    image = Image.open(io.BytesIO(base64.b64decode(obs.screenshot)))
    return ToolResponse(text=text, image=[process_image(image)])
