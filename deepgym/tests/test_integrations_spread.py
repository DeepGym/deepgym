"""The watch over prompts that teach a group-relative trainer nothing, and what TRL charts."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from deepgym.core import build_batch_result
from deepgym.exceptions import SandboxError
from deepgym.integrations import axolotl, spread, trl
from deepgym.models import BatchResult, Environment, RunResult
from deepgym.sandbox import error_result

RIGHT, LEFT = (Environment(task=word, verifier_code='return 1.0') for word in ('right', 'left'))


class _Client:
    """Passes an answer that starts with the environment's task, gives 'half' half, any other
    nothing, and 'down' no verdict."""

    def run_batch(self, env: Environment, outputs: list[str], **kwargs: object) -> BatchResult:
        results = []
        for output in outputs:
            passed = output.startswith(env.task)
            score = 1.0 if passed else 0.5 if output.startswith('half') else 0.0
            result = RunResult(
                score=score, passed=passed, output='', stderr='', exit_code=int(not passed),
                execution_time_ms=0.0, sandbox_id='fake', reward_components={'format': 1.0},
            )  # fmt: skip
            down = output.startswith('down')
            results.append(error_result(SandboxError('down')) if down else result)
        return build_batch_result(results, 0.0)


class _Trainer:
    """What a reward function can reach of TRL's trainer, which calls it with a whole batch."""

    def __init__(self, *reward_funcs: Callable, size: int = 2, process: int = 0, of: int = 1):
        self.reward_funcs, self.num_generations = list(reward_funcs), size
        self.model = SimpleNamespace(training=True)
        self.accelerator = SimpleNamespace(process_index=process, num_processes=of)

    def _log_metric(self, name: str, value: float) -> None:
        assert name not in self.logged  # else TRL would average the parts of one batch
        self.logged[name] = value

    def step(self, *answers: str, rows: str = '', prompts: list | None = None) -> dict[str, float]:
        """Return what one batch logs; *rows* has a letter per answer for its Axolotl gym."""
        before = self.accelerator.process_index * len(answers)
        for reward_fn in self.reward_funcs:
            self.logged: dict[str, float] = {}
            rewards = reward_fn(
                prompts=prompts
                or [f'task {(before + i) // self.num_generations}' for i in range(len(answers))],
                completions=list(answers),
                completion_ids=[[1]] * len(answers),
                log_metric=self._log_metric,
                data_source=list(rows or 'a' * len(answers)),
            )
            self.paid = asyncio.run(rewards) if asyncio.iscoroutine(rewards) else rewards
        return self.logged


@pytest.fixture()
def row_reward_fn(monkeypatch: pytest.MonkeyPatch) -> Callable:
    """Axolotl's reward function, for rows that name gym a (RIGHT) or b (LEFT)."""
    monkeypatch.setattr(axolotl, '_client', _Client)
    monkeypatch.setattr(axolotl, 'row_environment', lambda row, _: {'a': RIGHT, 'b': LEFT}[row])
    return axolotl.row_reward_fn


@pytest.fixture(params=['trl', 'trl_async', 'axolotl_rows'])
def reward_fn(request: pytest.FixtureRequest, row_reward_fn: Callable) -> Callable:
    """Each reward function TRL can be given."""
    if request.param == 'axolotl_rows':
        return row_reward_fn
    make = trl.make_trl_reward_fn if request.param == 'trl' else trl.make_trl_async_reward_fn
    return make(RIGHT, _Client())


Reports = Callable[[], list[logging.LogRecord]]


@pytest.fixture()
def reports(caplog: pytest.LogCaptureFixture) -> Reports:
    """Returns the watch's log lines so far, INFO and up, without those of other loggers."""
    caplog.set_level(logging.INFO, logger=spread.__name__)
    return lambda: [record for record in caplog.records if record.name == spread.__name__]


STALLED = ['wrong', 'worse'] * 30
"""A batch of 30 prompts with two answers each, none of which earns anything."""


@pytest.mark.parametrize(
    ('rewards', 'texts', 'why', 'advice'),
    [
        ([0.4, 0.4], 'aa', 'one answer was repeated', 'settling on one answer'),
        ([0.0, 0.0], 'ab', 'no answer earned anything', 'too hard'),
        ([1.0, 1.0], 'ab', 'every answer earned full marks', 'too easy'),
        ([0.4, 0.4], 'ab', 'all earned the same partial reward', 'stopped learning'),
        ([None, 1.0], 'ab', 'fewer than two answers got a verdict', 'stopped learning'),
    ],
)
def test_warns_and_says_why_once_most_prompts_taught_nothing(
    reports: Reports, rewards: list, texts: str, why: str, advice: str
) -> None:
    watch = spread.SpreadWatch('trainer')
    for nothing in (79, 80):  # in each block of 100
        for i in range(100):
            watch.record(*((rewards, texts) if i < nothing else ([0.0, None, 1.0], 'abc')))

    quiet, loud = reports()
    assert (quiet.levelname, loud.levelname) == ('INFO', 'WARNING')
    assert 'trainer: 79 of the last 100 prompts taught nothing' in quiet.getMessage()
    assert f'in 80 {why}' in loud.getMessage()
    assert advice in loud.getMessage() and advice not in quiet.getMessage()


def test_a_healthy_run_is_not_warned_about(reward_fn: Callable, reports: Reports) -> None:
    """Every prompt has two rewards, and partial credit rises before any answer passes."""
    trainer = _Trainer(reward_fn, size=4)

    for best in (1, 3):  # answers of four that earn half
        for _ in range(5):
            trainer.step(*(['half'] * best + ['wrong'] * (4 - best)) * 20)

    assert [record.levelname for record in reports()] == ['INFO', 'INFO']
    assert reports()[0].getMessage().endswith('0 of the last 100 prompts taught nothing.')


def test_shares_are_over_the_whole_batch(reward_fn: Callable) -> None:
    """Of four prompts one has two rewards; two of eight answers pass, one has no verdict."""
    answers = ['right', 'wrong', 'half', 'half!', 'wrong', 'worse', 'right', 'down']

    logged = _Trainer(reward_fn).step(*answers)

    assert logged == {
        'deepgym/pass_rate': 2 / 8,  # the mean reward is 3 / 8
        'deepgym/no_verdict': 1 / 8,
        'deepgym/no_spread': 3 / 4,
    }


def test_axolotl_gyms_of_different_sizes_count_by_their_answers(row_reward_fn: Callable) -> None:
    """Gym b passes 'left': it has one of the four prompts, and no other gym's answers."""
    answers = ['right', 'left', 'left', 'left', 'left', 'left', 'right', 'right']
    trainer = _Trainer(row_reward_fn)

    logged = trainer.step(*answers, rows='aabbaaaa')

    assert trainer.paid == [1, 0, 1, 1, 0, 0, 1, 1]
    assert logged['deepgym/pass_rate'] == 5 / 8
    assert logged['deepgym/no_spread'] == 3 / 4


def test_the_share_is_of_the_rewards_paid() -> None:
    """The trainer learns from the component, not from the score."""
    trainer = _Trainer(trl.make_trl_reward_fn(RIGHT, _Client(), component='format'))

    logged = trainer.step('right', 'wrong')

    assert trainer.paid == [1.0, 1.0]
    assert logged['deepgym/no_spread'] == 1.0


def test_a_repeated_prompt_counts_each_time(reward_fn: Callable) -> None:
    """One task in every row, as in the docs: TRL compares two answers at a time, not eight."""
    answers = ['right'] * 4 + ['wrong'] * 4

    logged = _Trainer(reward_fn).step(*answers, prompts=['the one task'] * 8)

    assert logged['deepgym/no_spread'] == 1.0


def test_calls_that_are_not_the_trainers_own_log_nothing(reward_fn: Callable) -> None:
    """A function of the user's around ours, a plain log_metric, an unknown trainer, none."""

    def own(completions: list[str], prompts: list, **kwargs: object) -> object:
        return reward_fn(completions, **kwargs)

    assert _Trainer(own).step('right', 'wrong') == {}
    unlike_trl = SimpleNamespace(log=lambda name, value: pytest.fail('logged'))
    for log_metric in (unlike_trl.log, SimpleNamespace.__init__, None):
        rewards = reward_fn(['right', 'wrong'], data_source=['a', 'a'], log_metric=log_metric)
        rewards = asyncio.run(rewards) if asyncio.iscoroutine(rewards) else rewards
        assert rewards == [1.0, 0.0]


def test_an_empty_batch_logs_nothing(reward_fn: Callable) -> None:
    trainer = _Trainer(reward_fn)

    assert trainer.step() == {}
    assert trainer.paid == []


def test_a_dataset_column_may_have_any_name() -> None:
    """TRL passes each column as a keyword."""
    score = trl.make_trl_reward_fn(RIGHT, _Client())
    columns = {'dg': ['x'], 'reward_fn': ['x'], 'kwargs': ['x'], 'batch': ['x']}

    assert score(completions=['right'], **columns) == [1.0]


def test_beside_other_reward_functions_nothing_is_judged(reports: Reports) -> None:
    """The trainer learns from their sum, so a function that has settled doesn't stall it."""

    def learning(completions: list[str], **kwargs: object) -> list[float]:
        return [float(i % 2) for i in range(len(completions))]

    settled = trl.make_trl_reward_fn(RIGHT, _Client(), component='format')
    trainer = _Trainer(learning, settled)

    logged = [trainer.step(*STALLED) for _ in range(4)]

    assert not reports()
    assert logged == [{'deepgym/pass_rate': 0.0, 'deepgym/no_verdict': 0.0}] * 4


def test_each_run_has_its_own_count(reward_fn: Callable, reports: Reports) -> None:
    first, second = _Trainer(reward_fn), _Trainer(reward_fn)
    for trainer in (first, first, first, second, second, second):
        trainer.step(*STALLED)
    assert not reports()

    second.step(*STALLED)

    assert [record.levelname for record in reports()] == ['WARNING']


def test_evaluation_is_left_out(reward_fn: Callable, reports: Reports) -> None:
    trainer = _Trainer(reward_fn)
    trainer.model.training = False

    logged = [trainer.step(*STALLED) for _ in range(4)]

    assert not reports()
    assert logged == [{'deepgym/pass_rate': 0.0, 'deepgym/no_verdict': 0.0}] * 4


@pytest.mark.parametrize(
    ('size', 'line', 'charted'),
    [
        (2, ['Rwww', 'wwww'], [1 / 2, 1.0]),  # whole prompts in each process
        # Prompts 3 and 5 of 7 are split, and only their answers differ.
        (3, ['wwwwwww', 'RRwwwRw', 'Rwwwwww'], [1.0, 1.0, 1.0]),
        (4, ['Rw', 'ww'], [None, None]),  # half a prompt in each
        (6, ['Rwwwwwww'] * 3, [None, None, None]),  # the second has two parts and none whole
    ],
)
def test_every_process_charts_whole_prompts_or_none_does(
    reward_fn: Callable, size: int, line: list[str], charted: list[float | None]
) -> None:
    """TRL lines up the processes' answers (R right, w wrong) and cuts the line into prompts.

    A value it can't average, or a name some process lacks, would warn at every step or hang.
    """
    logged = [
        _Trainer(reward_fn, size=size, process=i, of=len(line)).step(
            *({'R': 'right', 'w': 'wrong'}[answer] for answer in here)
        )
        for i, here in enumerate(line)
    ]

    assert [metrics.pop('deepgym/no_spread', None) for metrics in logged] == charted
    assert all(set(m) == {'deepgym/pass_rate', 'deepgym/no_verdict'} for m in logged)
