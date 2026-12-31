"""verl integration.

No-code setup: verl loads DeepGym's reward function straight from the package,
and each dataset row names its environment::

    reward:
      custom_reward_function:
        path: pkg://deepgym.integrations.verl
        name: compute_score
        reward_kwargs: {mode: daytona}   # optional: auto (default), daytona, local, apple

Build the rows with :func:`verl_rows` and save them with
``pandas.DataFrame(rows).to_parquet(path)``.

A run whose sandbox or verifier failed has no verdict, so the reward functions raise
:class:`~deepgym.exceptions.NoVerdictError` instead of returning a 0 that verl would
train on. verl's v1 trainer (the default since 0.9) then drops the sample; the legacy
trainer can't drop one from a reward function, so it stops. The agent loop in
:mod:`deepgym.integrations.verl_mask` drops the sample under v1 and masks it under the
legacy trainer.

For a fixed environment in your own reward module, use
:func:`make_verl_compute_score`; for custom training loops,
:func:`make_verl_reward_fn`.

Sources:
    - https://verl.readthedocs.io/en/latest/preparation/reward_function.html
    - https://github.com/volcengine/verl (verl/trainer/ppo/reward.py,
      verl/experimental/reward_loop/reward_manager/naive.py)
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from deepgym.adversarial import applies_patch, defined_names, loaded_names, public_names
from deepgym.call_slips import refuse_one_text
from deepgym.code_blocks import fenced_blocks, holds_diff, is_unfenced
from deepgym.core import DeepGym
from deepgym.exceptions import NoVerdictError
from deepgym.json_reading import whole_text
from deepgym.models import Environment, RunResult
from deepgym.registry import load_environment
from deepgym.sandboxes import Mode

logger = logging.getLogger(__name__)

_OPENS = re.compile(r'```[\w+-]*\n')
# End-of-turn/EOS tokens a decoder leaves when it keeps special tokens: <|im_end|>,
# <|endoftext|>, <|eot_id|>, <|end|>, </s>, <eos>, <end_of_turn>, DeepSeek's <｜...｜>.
_SPECIAL_TOKEN = re.compile(r'<\|[\w.-]+\|>|<｜[^｜<>]+｜>|</s>|<eos>|<end_of_turn>')


def _drop_trailing_special_tokens(response: str) -> str:
    """Return *response* without the special tokens (and whitespace) at its end.

    Walks back by index, so it stays linear in the response length however many
    tokens there are.
    """
    cut = None
    end = len(response.rstrip())
    while (start := response.rfind('<', 0, end)) != -1 and _SPECIAL_TOKEN.fullmatch(
        response, start, end
    ):
        cut = end = start
        while end and response[end - 1].isspace():
            end -= 1
    return response if cut is None else response[:cut]


def extract_code(response: str, env: Environment) -> str:
    """Return the code in *response* to grade for *env*.

    That is the last fenced code block that defines every name *env*'s verifier calls on
    the solution (:func:`~deepgym.adversarial.loaded_names`, less names that start with
    ``_``, which the prompt leaves out too), else the last that defines one of them
    (:func:`~deepgym.adversarial.defined_names`), so tests written after the answer are
    not what runs. With neither, if *env* takes a patch
    (:func:`~deepgym.adversarial.applies_patch`), it is the last that holds a diff, or the
    whole response if only the text around the blocks holds one. Without a diff, or if the
    verifier file can't be read (grading then has no verdict), it is the last fenced code
    block, and with no fenced code block the whole response.

    A fence in the code itself ends no block (:mod:`deepgym.code_blocks`). If every fence is in
    it, the whole response counts as a block too, in front of the others: it can be a program
    with an example in its docstring. A block that opens while the one before is still open counts
    only by the names it defines.

    Special tokens at the end (e.g. ``<|im_end|>``, ``</s>``), which decoding with
    ``skip_special_tokens=False`` leaves, are dropped first, and half a character is U+FFFD,
    as in the code that runs.
    """
    response = _drop_trailing_special_tokens(whole_text(response))
    ended = list(fenced_blocks(response, _OPENS))
    if not ended:
        return response
    every = sorted({*ended, *fenced_blocks(response, _OPENS, left_open=True)})
    blocks, programs = ([response[start:end] for start, end in part] for part in (ended, every))
    if is_unfenced(response):
        programs.insert(0, response)
    diffs = [text for text in (response, *blocks) if holds_diff(text)]
    if len(programs) == 1 and diffs != [response]:  # one choice: the verifier is not read
        return blocks[0]
    try:
        called, patched = set(public_names(loaded_names(env))), applies_patch(env)
    except (OSError, UnicodeDecodeError):  # a setup failure: the run gets no verdict
        return blocks[-1]
    defined = [called.intersection(defined_names(text)) for text in programs]
    some = [(text, names) for text, names in zip(programs, defined, strict=True) if names]
    every = [text for text, names in some if names == called]
    return (every or [text for text, _ in some] or (diffs if patched else []) or blocks)[-1]


@functools.cache
def _client(mode: Mode | None) -> DeepGym:
    return DeepGym(mode=mode)


@functools.cache
def _environment(name: str, variant: int) -> Environment:
    return load_environment(name, variant=variant)  # type: ignore[return-value]


def row_environment(data_source: str, extra_info: Mapping[str, Any] | None) -> Environment:
    """Return the environment a dataset row names (see :func:`verl_rows`), loaded once.

    That is ``extra_info['environment']`` (with optional ``extra_info['variant']``),
    else *data_source*.

    Raises:
        DeepGymError: If the named environment doesn't exist.
    """
    info = extra_info or {}
    return _environment(info.get('environment') or data_source, int(info.get('variant') or 0))


_NO_VERDICT_ADVICE = (
    "verl's v1 trainer drops this sample. Its legacy trainer can't mask a sample a reward "
    'function scored, so this stops training there: score with the deepgym_single_turn agent '
    'loop instead (deepgym.integrations.verl_mask), which masks it.'
)


def _score_one(dg: DeepGym, env: Environment, response: str) -> RunResult:
    # run_batch turns verifier and sandbox errors into a result without a verdict.
    return dg.run_batch(env, [extract_code(response, env)], max_parallel=1).results[0]


def reward_metrics(
    score: float,
    passed: bool | float,
    *,
    error: bool = False,
    sandbox_failure: bool | float = False,
    invalid_actions: int = 0,
) -> dict[str, float]:
    """Build the common metric fields verl batches across single-turn and multi-turn rows."""
    return {
        'score': score,
        'passed': float(passed),
        'error': float(error),
        'sandbox_failure': float(sandbox_failure),
        'invalid_actions': float(invalid_actions),
    }


def log_sandbox_failures(results: Iterable[RunResult]) -> bool:
    """Log each judged 0 that a failed step or sandbox led to, not the verifier or a Harbor
    task's tests (:func:`~deepgym.qa.evidence.provider_cause`), with the error behind it. Return
    whether there was one: what verl's rows call ``sandbox_failure``."""
    from deepgym.qa.evidence import provider_cause  # QA imports this module

    failed = [result for result in results if provider_cause(result)]
    for result in failed:
        kind = (result.metrics or {}).get('failure_kind', result.error_type)
        logger.warning('DeepGym scored 0 for a failed step or sandbox: %s: %s', kind, result.output)
    return bool(failed)


def _reward(result: RunResult) -> dict[str, float]:
    """Return the common verl metrics. Single-turn answers have zero invalid tool actions.

    Raises:
        NoVerdictError: If *result* got no verdict, so it has no reward to give.
    """
    from deepgym.qa.evidence import why_unscored  # QA imports this module

    if not result.has_verdict:
        reason = f'No verdict ({result.error_type}): {result.output}'
        raise NoVerdictError(reason, _NO_VERDICT_ADVICE, why_unscored(result))
    failed = log_sandbox_failures([result])
    return reward_metrics(result.score, result.passed, sandbox_failure=failed)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: dict | None = None,
    mode: Mode | None = 'auto',
    **kwargs: Any,
) -> dict[str, float]:
    """Score one verl response with the DeepGym environment its dataset row names.

    The environment is ``extra_info['environment']`` (with optional
    ``extra_info['variant']``), else *data_source*. The code :func:`extract_code`
    picks from the response is what gets run. Extra keyword arguments verl passes (e.g.
    ``reward_router_address``) are ignored.

    Args:
        data_source: verl's dataset name; the environment name if extra_info has none.
        solution_str: The model's decoded response.
        ground_truth: Unused; the environment's verifier holds the answers.
        extra_info: The row's extra_info.
        mode: DeepGym backend, set from verl's ``reward_kwargs``.
        **kwargs: Anything else verl passes.

    Returns:
        The same keys for every row, as verl requires to batch them: ``score``,
        ``passed`` (1.0 or 0.0), and ``error``: 0.0 here, and 1.0 where DeepGym's agent
        loops keep a sample without a verdict out of training. ``sandbox_failure`` is 1.0 for
        a 0 that a failed sandbox led to, not the verifier. ``invalid_actions`` is zero
        for single-turn answers. A patch that is malformed,
        doesn't apply or touches test infrastructure is the model's fault
        (``MODEL_FAULT_ERRORS``), so it scores 0.0 and is trained on.

    Raises:
        NoVerdictError: If the run got no verdict (sandbox or verifier failure, timeout,
            invalid score; see ``RunResult.has_verdict``), so verl keeps the sample out of
            training (see :mod:`deepgym.integrations.verl_mask`).
        DeepGymError: If the named environment doesn't exist.
        ValueError: If *mode* is a word that is no mode.
    """
    return _reward(
        _score_one(_client(mode), row_environment(data_source, extra_info), solution_str)
    )


def verl_rows(names: Sequence[str]) -> list[dict[str, Any]]:
    """Build verl dataset rows, one per environment name, for :func:`compute_score`.

    Each row has verl's standard fields (``data_source``, ``prompt``, ``ability``,
    ``reward_model``, ``extra_info``). Repeat rows to train on an environment more often.

    Raises:
        DeepGymError: If a named environment doesn't exist.
    """
    return [
        {
            'data_source': name,
            'prompt': [{'role': 'user', 'content': load_environment(name).task}],
            'ability': 'coding',
            'reward_model': {'style': 'rule', 'ground_truth': ''},
            'extra_info': {'environment': name},
        }
        for name in names
    ]


def make_verl_compute_score(
    env: Environment,
    dg: DeepGym | None = None,
) -> Callable[..., dict[str, float]]:
    """Create a reward function for one fixed environment, matching verl's interface.

    verl calls ``compute_score(data_source=..., solution_str=..., ground_truth=...,
    extra_info=..., **kwargs)``. Point ``reward.custom_reward_function`` at the
    module that holds the returned function; the ``deepgym_single_turn`` agent loop
    (:mod:`deepgym.integrations.verl_mask`) scores with it too.

    Args:
        env: DeepGym environment with verifier.
        dg: Optional DeepGym client (auto-created if None).

    Returns:
        A function returning what :func:`compute_score` returns, and raising
        :class:`~deepgym.exceptions.NoVerdictError` as it does.
    """
    _dg = dg or DeepGym(mode='auto')

    def compute_score(
        data_source: str,
        solution_str: str,
        ground_truth: Any = None,
        extra_info: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Score the code :func:`extract_code` picks from *solution_str*."""
        return _reward(_score_one(_dg, env, solution_str))

    return compute_score


def make_verl_reward_fn(
    env: Environment,
    dg: DeepGym | None = None,
) -> Callable[[dict], list[float | None]]:
    """Create a batch reward function for verl custom training loops.

    For use when you have direct access to the training loop and want
    to score batches of outputs at once (more efficient than per-sample).

    Args:
        env: DeepGym environment with verifier.
        dg: Optional DeepGym client (auto-created if None).

    Returns:
        Callable taking a data batch dict and returning one score per output, or None
        for an output that got no verdict (its sandbox or verifier failed): leave that
        sample out of the loss and of its group's statistics. Like
        :func:`compute_score`, it runs the code :func:`extract_code` picks. The share
        without a verdict is watched (:class:`~deepgym.integrations.reward.MaskedRate`).
    """
    # Imported here: deepgym.integrations.reward imports this module.
    from deepgym.integrations.reward import MaskedRate

    _dg = dg or DeepGym(mode='auto')
    masked = MaskedRate('verl batch reward function')

    def reward_fn(data_batch: dict) -> list[float | None]:
        """Score a verl data batch against the DeepGym environment.

        Args:
            data_batch: Dict with 'responses' or 'completions' key
                        containing decoded output strings.

        Returns:
            One score per output; None where there was no verdict.
        """
        outputs = data_batch.get('responses', data_batch.get('completions', []))
        refuse_one_text(outputs)
        if not outputs:
            return []
        if isinstance(outputs[0], list):
            raise ValueError('Token ID inputs not yet supported. Pass decoded strings.')
        solutions = [extract_code(output, env) for output in outputs]
        batch = _dg.run_batch(env, solutions, max_parallel=min(len(outputs), 32))
        masked.record_batch(batch, outputs)
        return [r.score if r.has_verdict else None for r in batch.results]

    return reward_fn
