"""A block that opens while the one before it is still open. A model breaks off in the middle of its
code, says why and starts again, and only the second block has a closing fence."""

from __future__ import annotations

import pytest

from deepgym import DeepGym, Environment
from deepgym.integrations.reward import RewardFunction
from deepgym.integrations.verl import extract_code
from tests.test_extract_code import HELPER, LCS, NAIVE, SOLUTION, TESTS

_BROKEN_OFF = (
    'def longest_common_subsequence(text1, text2):\n    row = [0] * (len(text2\n\n'
    "Wait, that isn't enough. I need the row before too.\n\n"
)
_EXAMPLE = '    """\n    ```python\n    longest_common_subsequence("ab", "b")\n    ```\n    """\n'
_DOCUMENTED = str(SOLUTION).replace(':\n', f':\n{_EXAMPLE}', 1)


@pytest.mark.parametrize(
    ('reply', 'graded'),
    [
        (f'```python\n{_BROKEN_OFF}```python\n{SOLUTION}```\n', SOLUTION),
        (f'```python\n{NAIVE}\n# Wait, that is always 0.\n```python\n{SOLUTION}```\n', SOLUTION),
        (f'```\n$ pytest\n1 failed\n```python\n{SOLUTION}```\n', SOLUTION),
        (f'```python\n{NAIVE}````python\n{SOLUTION}````\n', SOLUTION),
        (f'```python\n{_BROKEN_OFF}```python\n{_DOCUMENTED}```\n', _DOCUMENTED),
        (f'```python\n{_BROKEN_OFF}```python\n{SOLUTION}```\nSo:\n```\n{TESTS}```\n', SOLUTION),
        (f'```python\n{NAIVE}```python\n{SOLUTION}```python\n{TESTS}```\n', SOLUTION),
        # These were read right before.
        (f'```python\n{_BROKEN_OFF}```python\n{NAIVE}```python\n{SOLUTION}```\n', SOLUTION),
        (f'```python\n{SOLUTION}```python\n{TESTS}```\n', SOLUTION),
        (f'```python\n{HELPER}```python\n```\n{SOLUTION}```\n```\n{TESTS}```\n', SOLUTION),
        (f'```python\n{SOLUTION}```python\n{NAIVE}', SOLUTION),
        (f'```python\n{SOLUTION}```\n{NAIVE}```python\n{TESTS}```\n', SOLUTION),
    ],
    ids=[
        'broke-off',
        'a-whole-draft',
        'behind-a-log',
        'four-backticks',
        'an-example-in-its-docstring',
        'tests-behind-it',
        'the-second-of-three',
        'the-last-of-three',
        'tests-in-the-second',
        'a-bare-fence-behind-it',
        'a-second-one-without-an-end',
        'code-between-two-blocks',
    ],
)
def test_the_last_block_that_defines_what_is_called_counts_also_behind_an_open_one(
    reply: str, graded: str
) -> None:
    assert extract_code(reply, LCS) == graded


def test_a_right_answer_behind_a_draft_that_broke_off_scores_in_full() -> None:
    reward = RewardFunction(LCS, DeepGym(mode='local'))

    assert reward([f'```python\n{_BROKEN_OFF}```python\n{SOLUTION}```\n']) == [1.0]


def _patch(line: str) -> str:
    return f'--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a = 1\n+{line}\n'


@pytest.mark.parametrize(
    ('verifier', 'blocks'),
    [
        ('return 1.0\n', ('print(4)\n', '4\n')),
        ('from deepgym_solution import apply_patch\n', (_patch('a = 2'), _patch('a = 3'))),
    ],
    ids=['a-script', 'a-patch'],
)
def test_where_nothing_is_called_the_next_fence_only_ends_the_block(
    verifier: str, blocks: tuple[str, str]
) -> None:
    env = Environment(task='t', verifier_code=verifier)
    first, second = blocks

    assert extract_code(f'```\n{first}```text\n{second}```\n', env) == first
