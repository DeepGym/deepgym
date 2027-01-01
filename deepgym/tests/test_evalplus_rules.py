"""The problems of HumanEval+ and MBPP+ where an output need not equal the reference's: each takes
every right answer, and no wrong one."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from deepgym import DeepGym
from deepgym.models import Environment

scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from evalplus_rules import RULES  # noqa: E402
from import_evalplus import compute_expected_outputs, generate_evalplus_verifier  # noqa: E402


class _Problem(NamedTuple):
    """A problem with its answers, each the expression that its function is."""

    name: str
    inputs: list[list]
    reference: str
    right: str
    """An answer whose outputs are not those of the reference."""
    wrong: list[str]


_PROBLEMS = {
    'HumanEval/32': _Problem(
        'find_zero',
        [[[1, 2]], [[-6, 11, -6, 1]], [[-6e12, 11e12, -6e12, 1e12]]],
        'lambda xs: {2: -0.5, 4: 1.0}[len(xs)]',
        'lambda xs: {2: -0.5, 4: 3 + 1e-9}[len(xs)]',
        ['lambda xs: {2: -0.5, 4: 3.01}[len(xs)]', 'lambda xs: -3.0', 'lambda xs: None'],
    ),
    'Mbpp/2': _Problem(
        'similar_elements',
        [[(3, 4, 5, 6), (5, 7, 4, 10)], [(1, 2), ()], [(9, 200, 17), (17, 9, 200)]],
        'lambda a, b: tuple(set(a) & set(b))',
        'lambda a, b: [x for x in b[::-1] if x in a]',
        [
            'lambda a, b: set(a) | set(b)',
            'lambda a, b: [x for x in a if x in b][:2]',
            'lambda a, b: [*(set(a) & set(b)), None]',
        ],
    ),
    'Mbpp/7': _Problem(
        'find_char_long',
        [['Please move back to stream'], ['Jing Eco and Tech'], ['']],
        r"lambda text: re.findall(r'\b\w{4,}\b', text)",
        'lambda text: {word for word in text.split() if len(word) > 3}',
        [
            'lambda text: [word for word in text.split() if len(word) > 4]',
            'lambda text: [word for word in text.split() if len(word) > 2]',
            "lambda text: ' '.join(word for word in text.split() if len(word) > 3)",
        ],
    ),
    'Mbpp/111': _Problem(
        'common_in_nested_lists',
        [[[[12, 18, 23], [7, 12, 18, 24], [1, 12, 18]]], [[[5, 6], [6, 7], [7, 8]]]],
        'lambda rows: list(set.intersection(*map(set, rows)))',
        'lambda rows: set.intersection(*map(set, rows))',
        [
            'lambda rows: [x for row in rows for x in row]',
            'lambda rows: list(set(rows[0]) & set(rows[1]))',
            'lambda rows: [set.intersection(*map(set, rows))]',
        ],
    ),
    'Mbpp/140': _Problem(
        'extract_singly',
        [[[(3, 4, 5), (4, 5, 7), (1, 4)]], [[]]],
        'lambda rows: {x for row in rows for x in row}',
        'lambda rows: list(dict.fromkeys(x for row in rows for x in row))',
        [
            'lambda rows: list(rows[0]) if rows else []',
            'lambda rows: [x for row in rows for x in row if sum(x in r for r in rows) == 1]',
            'lambda rows: rows',
        ],
    ),
    'Mbpp/232': _Problem(
        'larg_nnum',
        [[[10, 20, 50, 70, 90, 20, 100], 2], [[8, 7, 8, 5], 2], [[3], 0]],
        'lambda items, n: heapq.nlargest(n, items)',
        'lambda items, n: sorted(items)[len(items) - n:]',
        [
            'lambda items, n: sorted(set(items))[-n:]',
            'lambda items, n: heapq.nsmallest(n, items)',
            'lambda items, n: heapq.nlargest(n + 1, items)',
        ],
    ),
    'Mbpp/558': _Problem(
        'digit_distance_nums',
        [[1, 2], [123, 256], [12345, 9], [100, 99]],
        'lambda a, b: sum(abs(int(x) - int(y)) for x, y in zip(str(a), str(b)))',
        "lambda a, b: sum(abs(int(x) - int(y)) for x, y in zip(f'{a:09}', f'{b:09}'))",
        [
            "lambda a, b: sum(abs(int(x) - int(y)) for x, y in zip(f'{a:<09}', f'{b:<09}'))",
            'lambda a, b: abs(a - b)',
            'lambda a, b: abs(sum(map(int, str(a))) - sum(map(int, str(b))))',
        ],
    ),
    'Mbpp/579': _Problem(
        'find_dissimilar',
        [[(3, 4, 5, 6), (5, 7, 4, 10)], [(), (1, 2)], [(21, 34, 25), (34, 36)]],
        'lambda a, b: tuple(set(a) ^ set(b))',
        'lambda a, b: [x for x in b + a if (x in a) != (x in b)]',
        [
            'lambda a, b: tuple(set(a) - set(b))',
            'lambda a, b: tuple(set(a) | set(b))',
            'lambda a, b: [set(a) - set(b), set(b) - set(a)]',
        ],
    ),
    'Mbpp/581': _Problem(
        'surface_Area',
        [[3, 4], [4, 5], [10, 20]],
        'lambda b, s: 2 * b * s + b**2',
        'lambda b, h: round(b**2 + 2 * b * math.hypot(b / 2, h))',
        [
            'lambda b, h: 2 * b * h',
            'lambda b, h: int(b**2 + 2 * b * math.hypot(b / 2, h))',
            'lambda b, h: round(b**2 + 2 * b * math.hypot(b, h))',
        ],
    ),
    'Mbpp/737': _Problem(
        'check_str',
        [['annie'], ['dawood'], ['Else'], ['']],
        "lambda text: re.search('^[aeiouAEIOU][A-Za-z0-9_]*', text)",
        "lambda text: text[:1] in set('aeiouAEIOU')",
        [
            "lambda text: text[:1] in set('aeiou')",
            "lambda text: 'Valid' if text[:1] in set('aeiouAEIOU') else 'Invalid'",
            "lambda text: re.search('[aeiouAEIOU]', text)",
        ],
    ),
    'Mbpp/769': _Problem(
        'Diff',
        [[[10, 15, 20, 25, 30], [25, 40]], [[], [1, 2]], [[1, 1, 2], [2]]],
        'lambda a, b: list(set(a) - set(b)) + list(set(b) - set(a))',
        'lambda a, b: [x for x in b + a if (x in a) != (x in b)]',
        [
            'lambda a, b: [x for x in a if x not in b]',
            'lambda a, b: a + b',
            'lambda a, b: [x for x in a if x in b]',
        ],
    ),
    'Mbpp/787': _Problem(
        'text_match_three',
        [['ac'], ['abbbba'], ['caabbb'], ['abb']],
        "lambda text: re.search('ab{3}?', text)",
        "lambda text: 'abbb' in text",
        [
            "lambda text: 'abb' in text",
            "lambda text: re.match('ab{3}', text)",
            "lambda text: 'Found a match!' if 'abbb' in text else 'Not matched!'",
        ],
    ),
    'Mbpp/794': _Problem(
        'text_starta_endb',
        [['aabbbb'], ['aabAbbbc'], ['xab'], ['b']],
        "lambda text: re.search('a.*?b$', text)",
        "lambda text: 'a' in text and text.endswith('b')",
        [
            "lambda text: text.startswith('a') and text.endswith('b')",
            "lambda text: text.endswith('b')",
            "lambda text: re.search('a.*?b', text)",
        ],
    ),
}


def test_each_rule_is_tried() -> None:
    assert _PROBLEMS.keys() == RULES.keys()


def _passed(task_id: str, *ways: str) -> list[bool]:
    """Whether the reference passes, and each answer that writes the function in one of *ways*."""
    name, inputs, reference, *_ = _PROBLEMS[task_id]
    answers = [f'import heapq, math, re\n\n{name} = {way}\n' for way in (reference, *ways)]
    outputs = compute_expected_outputs('', answers[0], name, inputs)
    verifier = generate_evalplus_verifier(task_id, name, inputs, [], outputs, atol=1e-4)
    env = Environment(task='t', verifier_code=verifier)
    batch = DeepGym(mode='local').run_batch(env, answers, max_parallel=2)
    assert all(result.has_verdict for result in batch.results)
    return [result.passed for result in batch.results]


@pytest.mark.parametrize('task_id', _PROBLEMS)
def test_a_problem_takes_each_right_answer_and_no_wrong_one(task_id: str) -> None:
    *_, right, wrong = _PROBLEMS[task_id]

    assert _passed(task_id, right, *wrong) == [True, True, False, False, False]


def test_an_output_that_is_false_says_that_there_is_no_match() -> None:
    """The tasks' own tests ask for that, as in `assert not text_match_three("ac")`."""
    outputs = ['None', 'False', '[]', '0', "''", "'Not matched!'"]

    passed = _passed(
        'Mbpp/787', *(f"lambda text: re.search('ab{{3}}', text) or {output}" for output in outputs)
    )

    assert passed == [True, True, True, True, True, True, False]
