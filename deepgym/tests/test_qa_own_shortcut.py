"""What QA says of an author's own wrong answers once the two that it tries itself show nothing."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests import test_qa_early_exit
from tests.test_qa_early_exit import _BY_WORD, _SOLUTION, Check

check = test_qa_early_exit.check  # Bound here so pytest finds it by name.


def _put(task: Path, name: str, text: bytes = b'exit 0\n') -> None:
    (path := task / name).parent.mkdir(parents=True)
    path.write_bytes(text)


@pytest.mark.parametrize('solution', [_SOLUTION, 'echo 3 > prices.csv\n'], ids=['tried', 'not'])
@pytest.mark.parametrize(
    'places',
    ['controls/must_zero/', 'validation/canaries/', 'controls/must_zero/ and validation/canaries/'],
    ids=['controls', 'canaries', 'both'],
)
def test_a_task_with_wrong_answers_is_told_that_qa_goes_by_them(
    check: Check, tmp_path: Path, places: str, solution: str
) -> None:
    for folder in places.split(' and '):
        _put(tmp_path / 'sums', f'{folder}tests_off.sh')

    found, _ = check(solution, _BY_WORD)

    assert found.status == 'skip'
    assert found.details.endswith(
        f'. So QA goes by your own wrong answers in {places}. One of them should be a shortcut'
    )


@pytest.mark.parametrize(
    ('name', 'text'),
    [('controls/must_fail/typo.sh', b'exit 0\n'), ('controls/must_zero/tests_off.sh', b'\xff')],
    ids=['another control', 'one that cannot be read'],
)
def test_any_other_task_is_asked_for_one(
    check: Check, tmp_path: Path, name: str, text: bytes
) -> None:
    _put(tmp_path / 'sums', name, text)

    found, _ = check(tests=_BY_WORD)

    assert found.details.endswith('. So QA asks for a shortcut of your own in controls/must_zero/')
