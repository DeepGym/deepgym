"""Plain words for the names a run's record carries: its ``error_type``, and why its agent stopped.

The per-trace QA check :func:`deepgym.qa.trace_checks.no_verdict` and the DeepGym UI's
``GET /api/glossary`` read these, so both say the same thing. The words for QA checks are
:data:`deepgym.qa.report.CHECK_WORDS`, beside the table that prints them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepgym.models import MODEL_FAULT_ERRORS

if TYPE_CHECKING:
    from deepgym.agents.base import TerminationReason

MODEL_FAULT_WORDS: dict[str, str] = {
    'invalid_patch': (
        "The agent's answer was not a patch that changes a file. That is the agent's own "
        'fault, so the episode was graded as a fail.'
    ),
    'patch_apply_failed': (
        "The agent's patch did not apply to the code. That is the agent's own fault, so the "
        'episode was graded as a fail.'
    ),
    'test_infra_tampering': (
        "The agent's patch changed the tests or the grading setup. That is the agent's own "
        'fault, so the episode was graded as a fail.'
    ),
    'policy_sandbox_failure': (
        "The agent broke, hung or used up its own sandbox. That is the agent's own fault, so "
        'the episode was graded as a fail.'
    ),
    'solution_timeout': (
        "The agent's solution ran past its time limit. That is the agent's own fault, so the "
        'episode was graded as a fail.'
    ),
    'solution_error': (
        "The agent's solution crashed, or broke the verifier once its output was read. That is "
        "the agent's own fault, so the episode was graded as a fail."
    ),
    'desktop_action_failure': (
        "A click, key, type or screenshot failed on a desktop once the agent's first action "
        'was sent. What the agent types or starts can hang or break the desktop, so the '
        'episode was graded as a fail.'
    ),
    'capture_provider_failure': (
        "The sandbox provider failed while the agent's work was taken off a Windows desktop "
        'or unpacked for the verifier, after the agent had acted. The agent is an '
        'administrator on that desktop, and the archive unpacked is its own, so either may '
        'be why, and the episode was graded as a fail.'
    ),
}
"""What each error type of ``MODEL_FAULT_ERRORS`` means on a result with a verdict."""

NO_VERDICT_REASONS: dict[str, str] = {
    'provider_error': (
        "The model provider, the sandbox provider or the network failed, in the agent's run or "
        "in a judge model's call, or the provider turned down the account or (before any model "
        'output) the task. So the episode was not graded.'
    ),
    'setup_error': (
        "The setup stopped the run, so it was not graded: the agent's CLI was missing or refused "
        'to run, the first request to the model failed (for a bad model name or header, for '
        "example), or the model's server did not keep the response that the next request goes on "
        'from.'
    ),
    'login_limit': (
        'The login that the model was asked with had reached its limit, so there was no answer '
        'to grade.'
    ),
    'model_mismatch': (
        'Another model than the one requested answered, so the verifier never ran and the '
        'episode was not graded.'
    ),
    'sandbox_error': (
        'The sandbox failed (it died, was evicted or could not run the code), so the verifier '
        'could not judge the episode.'
    ),
    'sandbox_full': (
        'The sandbox had too little free disk space or inodes left to start the code under '
        'test before the agent acted (or in a run with no agent), so the verifier could not '
        'judge the episode.'
    ),
    'unsettled_write': (
        "The app might still apply changes the agent's tools asked for, and the environment "
        'could not confirm they were done, so the verifier did not run.'
    ),
    'verifier_error': (
        'The verifier crashed, could not be uploaded, or printed no valid verdict, so it '
        'judged nothing.'
    ),
    'incompatible_task': (
        "The task can't run on the backend or with the agent it was given (a desktop task on a "
        'backend with no display, a CLI agent on a task that allows no shell or no calls to its '
        'model provider, a multi-turn task given one answer instead of an agent), so DeepGym '
        'refused it before the agent acted and nothing was judged.'
    ),
    'runtime_error': "The verifier's own code raised an error, so it judged nothing.",
    'import_error': 'The verifier could not import a module it needs, so it judged nothing.',
    'invalid_score': (
        'The verifier returned a score outside 0 to 1, or no number, which is a verifier bug, '
        'so it judged nothing.'
    ),
    'judge_error': "The judge model's call failed or gave no usable grade, so it judged nothing.",
    'timeout': (
        "The environment's setup ran out of time, or stopping a CLI agent's processes did "
        'before the agent acted, or the verifier (or a call in its own code) did before it was '
        "seen to read the agent's answer, so nothing was judged. Later it is the agent's "
        'fault: stopping its processes after it acted (policy_sandbox_failure) or the verifier '
        'after that read (solution_timeout).'
    ),
    'no_verifier': 'The environment has no final verifier, so nothing could judge the episode.',
    'missing_archive': "The task's code archive was missing, so nothing was judged.",
    'extract_failed': "The task's code archive could not be unpacked, so nothing was judged.",
    'invalid_task': "The task's test command is blank, so nothing ran and nothing was judged.",
    'unsupported_runner': 'DeepGym has no test runner for this task, so nothing was judged.',
    'clone_failed': "The task's repository could not be cloned, so nothing was judged.",
    'checkout_failed': "The task's base commit could not be checked out, so nothing was judged.",
    'setup_failed': "The task's setup commands failed before its tests ran, so nothing was judged.",
    'validation_timeout': (
        "Grading ran out of time before the task's tests started, so nothing was judged."
    ),
    'validation_error': "git could not find the task's repository, so nothing was judged.",
    'test_patch_failed': (
        "The task's own test patch could not be read or applied, so nothing was judged."
    ),
    'preflight_failed': (
        "A test command of the task cannot run in this environment, found before the agent's "
        'patch was applied, so nothing was judged.'
    ),
    'validation_uncertain': (
        "The task's tests passed, but the patch also changed files that may affect them (a "
        'config key, a file the test command names), so the pass was not trusted and the '
        'episode was not graded.'
    ),
    'deadline_exceeded': (
        'The OpenRLHF reward request ran out of time before this sample was graded, so it has '
        "no verdict. If the model's code had at least 130 of the 150 seconds to itself, it gets "
        'a reward of 0.'
    ),
    'prompt_mismatch': (
        "The prompt was not found in the text OpenRLHF sent, so the model's answer could not "
        'be separated from it and was not graded.'
    ),
    'interrupted': 'The run was interrupted before it was graded.',
    'incomplete': 'The trace ends before any result, so nothing was judged.',
    'unknown_error': 'An unexpected error stopped the grading.',
}
"""Why a result has no verdict, in plain words, by its ``error_type``."""

TERMINATION_WORDS: dict[TerminationReason, str] = {
    'completed': 'The agent finished on its own.',
    'turn_budget': 'The agent used up its turn limit, so its run was cut short.',
    'time_budget': "The agent's time limit ran out, so its run was cut short.",
    'cost_budget': 'The agent reached its spending limit, so its run was cut short.',
    'session_done': 'The environment ended the episode: the task was over or hit its step limit.',
    'refusal': (
        "The model refused the task, or the provider's content filter stopped the reply of an "
        'agent that asks the model once.'
    ),
    'safety_check': (
        "The provider's safety system blocked the run, or moved it to another model, after "
        'the model had started to answer.'
    ),
    'error': (
        "An error that was not the provider's stopped the agent. For example, its CLI exited "
        'before finishing, Codex reported an error DeepGym does not recognize, a reply stopped '
        'partway through a tool call, or an OpenAI content filter cut a reply of a tool or '
        'computer agent.'
    ),
    'provider_error': (
        'The model provider, the sandbox provider or the network failed, or the provider '
        'turned down the account or (before any model output) the task, so the agent stopped.'
    ),
    'setup_error': (
        'The setup stopped the agent: its CLI was missing or refused to run, the first request to '
        "the model failed (for a bad model name or header, for example), or the model's server did "
        'not keep the response that the next request goes on from.'
    ),
    'output_limit': (
        'The run was cut short at an output limit: the reply of an agent that asks the model '
        "once hit the model's output maximum or context window, a reply the provider cut met a "
        "budget set to stop there, or the agent's CLI printed more than the host keeps."
    ),
    'token_limit': (
        "The provider ended a reply at a token limit, the request's output maximum or the "
        "model's context window, and the run could not go on, so it was cut short."
    ),
    'model_mismatch': 'Another model than the one requested answered.',
}
"""Why an agent stopped, by ``TerminationReason``. They never say whether the episode was
graded: the result's own ``has_verdict`` and ``error_type`` say that."""


def no_verdict_reason(error_type: str | None) -> str:
    """Why a result with *error_type* and no verdict has none, in plain words.

    A missing error type, or a model-fault one (which lacks a verdict only with the
    verifier-error exit code 2), counts as a verifier error, as the console stores it.
    """
    key = error_type if error_type and error_type not in MODEL_FAULT_ERRORS else 'verifier_error'
    return NO_VERDICT_REASONS.get(
        key,
        f"The verifier reported {error_type!r}, which is not the agent's fault, so it gave "
        'no verdict.',
    )
