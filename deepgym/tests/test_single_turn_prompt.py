"""The prompt the single-turn harness sends: the task, then which code block is graded."""

from pathlib import Path

import pytest

from deepgym import DeepGym, Environment
from deepgym.integrations.verl import extract_code, verl_rows
from deepgym.traces.completion import single_turn_prompt
from tests.single_turn_support import single_turn
from tests.test_extract_code import LCS, _calls, fenced


def test_the_prompt_names_the_block_that_is_graded() -> None:
    rule = (
        'Your reply is graded on its last fenced code block that defines '
        '`longest_common_subsequence`, or its last fenced code block if none does, or all '
        'of it if it has no fenced code block.'
    )

    assert single_turn_prompt(LCS) == f'{LCS.task.rstrip()}\n\n{rule}'


def test_the_prompt_names_every_function_the_verifier_calls_or_none() -> None:
    script = Environment(task='Print 4.\n', verifier_code='return 1.0\n')
    shapes = Environment(
        task='Write `area(r)` and `scale(x)` with the given `unit()`.',
        verifier_code=(
            'from deepgym_solution import load_solution\n'
            'sol = load_solution(solution_path)\n'
            'assert sol.area(0) == 0\n'
            'return float(sol.area(1) + sol.scale(2) == 5)\n'
        ),
    )

    assert single_turn_prompt(script) == (
        'Print 4.\n\nYour reply is graded on its last fenced code block, or all of it if it '
        'has no fenced code block.'
    )
    assert single_turn_prompt(shapes).endswith(
        'Your reply is graded on its last fenced code block that defines `area` and `scale`, '
        'else its last that defines one of them, else its last fenced code block, or all of '
        'it if it has no fenced code block.'
    )


def test_the_prompt_leaves_out_names_that_start_with_an_underscore() -> None:
    env = Environment(
        task='Write `area(r)`.',
        verifier_code=(
            'from deepgym_solution import load_solution\n'
            'sol = load_solution(solution_path)\n'
            "if hasattr(sol, '_table'):\n"
            '    return 0.0\n'
            "return float(sol.__name__ == 'solution' and sol.area(1) == 3)\n"
        ),
    )

    assert 'that defines `area`, or its last' in single_turn_prompt(env)
    assert '_table' not in single_turn_prompt(env)


@pytest.mark.parametrize(
    ('verifier', 'blocks', 'rule'),
    [
        (
            'from deepgym_solution import load_solution\n'
            'sol = load_solution(solution_path)\n'
            "if not hasattr(sol, '_table'):\n"
            '    return 0.0\n'
            'return float(sol.solve(3) == 9)\n',
            (
                '_table = {3: 9}\n\n\ndef solve(x):\n    return _table[x]\n',
                'def solve(x):\n    return x * x\n',
            ),
            'its last fenced code block that defines `solve`, or its last',
        ),
        (
            _calls('_impl'),
            ('def _impl(x):\n    return x\n', 'assert True\n'),
            'graded on its last fenced code block, or all of it',
        ),
    ],
    ids=['solve-and-a-private-name', 'only-a-private-name'],
)
def test_grading_leaves_out_the_names_the_prompt_leaves_out(
    verifier: str, blocks: tuple[str, str], rule: str
) -> None:
    """The prompt points at the last block, by `solve` or by no name, and so does grading."""
    env = Environment(task='t', verifier_code=verifier)

    assert rule in single_turn_prompt(env)
    assert extract_code(fenced(*blocks), env) == blocks[-1]


def test_the_trace_holds_the_prompt_that_was_sent(tmp_path: Path) -> None:
    """The verifier changed while the model answered: the trace keeps what was sent."""
    verifier = tmp_path / 'verifier.py'
    verifier.write_text(_calls('first'))
    env = Environment(task='t', verifier_path=verifier)
    sent = single_turn_prompt(env)
    verifier.write_text(_calls('second'))

    trace, _ = single_turn(DeepGym(mode='local'), env, 'def first(x):\n    return x\n', prompt=sent)

    assert trace.steps[0].messages[0].content == sent
    assert sent != single_turn_prompt(env)  # built now, it would name `second`


def test_training_rows_send_the_task_alone() -> None:
    """Training prompts stay as they were: only the single-turn harness adds the rule."""
    (row,) = verl_rows(['longest_common_subsequence'])

    assert row['prompt'] == [{'role': 'user', 'content': LCS.task}]
