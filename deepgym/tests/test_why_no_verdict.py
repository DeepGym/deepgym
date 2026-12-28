"""The warning about samples without a verdict says why, in one line that can be searched for."""

from __future__ import annotations

import logging

import pytest

from deepgym.integrations.reward import MASKED_BATCH, MaskedRate
from deepgym.models import RunResult
from deepgym.qa.evidence import why_unscored

_NO_NAMESPACE = 'Verifier error: NoNamespaceError: could not start the solution'
_BLOCK = f'of the last {MASKED_BATCH} samples got no verdict and were kept out of training'


def _logged(caplog: pytest.LogCaptureFixture, whys: list[str]) -> str:
    """What a trainer logs of a block in which each of *whys* cost a sample its verdict."""
    rate = MaskedRate('trainer')
    caplog.set_level(logging.INFO, logger='deepgym.integrations.reward')
    for why in whys:
        rate.record(masked=True, why=why)
    for _ in range(MASKED_BATCH - len(whys)):
        rate.record(masked=False)
    (record,) = caplog.records
    return record.getMessage()


def test_the_most_frequent_error_is_named_with_its_count(caplog: pytest.LogCaptureFixture) -> None:
    whys = ['the key is refused', *[f'{_NO_NAMESPACE}.'] * 4, 'E2B is down', 'the key is refused']

    line = _logged(caplog, whys)

    assert line.startswith(
        f'trainer: 7 {_BLOCK} (7 of 100 this run). Most frequent error, in 4 of the 7: '
        f'"{_NO_NAMESPACE}". 2 other errors, in 3 of the 7. longest quarter unavailable'
    )
    assert '\n' not in line


def test_errors_that_differ_in_an_id_only_are_one(caplog: pytest.LogCaptureFixture) -> None:
    whys = ['the key is refused', *(f'sandbox i{n}x is gone' for n in range(5))]

    line = _logged(caplog, whys)

    assert (
        ', in 5 of the 6, for example: "sandbox i0x is gone". 1 other error, in 1 of the 6. '
        in line
    )


def test_a_trainer_of_ones_own_need_not_say_why(caplog: pytest.LogCaptureFixture) -> None:
    rate = MaskedRate('trainer')
    for i in range(MASKED_BATCH):
        rate.record(masked=i < 6)

    assert f'6 {_BLOCK} (6 of 100 this run). longest quarter unavailable' in caplog.text


def test_a_key_stays_out_of_the_log_and_a_long_error_ends_in_dots(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The key stands where the error is cut, so half of it would be left if that came first."""
    key = 'sk-ant-api03-' + 'Ab1' * 30
    line = _logged(caplog, [f'{"x" * 480} {key} \x1b[2J{"y" * 5_000}'] * 6)

    assert 'sk-ant' not in line and 'Ab1' not in line and '\x1b' not in line
    assert '..."' in line and 'yyyy' * 100 not in line and len(line) < 1_000
    assert 'x' * 480 in line


def _result(error_type: str | None, output: str) -> RunResult:
    return RunResult(
        score=0.0,
        passed=False,
        output=output,
        stderr='',
        exit_code=2,
        execution_time_ms=0.0,
        sandbox_id='fake',
        error_type=error_type,
    )


@pytest.mark.parametrize(
    ('error_type', 'said'),
    [
        ('sandbox_error', _NO_NAMESPACE),
        ('provider_error', 'RateLimitError: Error code: 429'),
        ('incompatible_task', "This task needs an image. Use DeepGym(mode='docker')"),
    ],
)
def test_what_deepgym_or_a_provider_wrote_is_repeated(error_type: str, said: str) -> None:
    assert why_unscored(_result(error_type, f'{said}\nTraceback (most recent call last):')) == said


@pytest.mark.parametrize(
    ('error_type', 'why'),
    [
        ('runtime_error', "The verifier's own code raised an error, so it judged nothing"),
        ('judge_error', "The judge model's call failed or gave no usable grade"),
        ('verifier_error', 'The verifier crashed, could not be uploaded, or printed no valid'),
        ('timeout', 'The setup ran out of time, or the verifier did before'),
        ('of_its_own', "The verifier reported 'of_its_own'"),
        (None, 'The verifier crashed, could not be uploaded, or printed no valid'),
    ],
)
def test_nothing_that_an_answer_can_have_printed_is_repeated(
    error_type: str | None, why: str
) -> None:
    """A verifier can put it into the words of an error that it reports itself."""
    said = why_unscored(_result(error_type, 'Verifier error: ValueError: what the answer printed'))

    assert said.startswith(why) and 'answer printed' not in said
