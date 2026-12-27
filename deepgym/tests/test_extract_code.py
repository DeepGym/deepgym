"""Which fenced code block of a single-turn answer is graded, on every path that grades one."""

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym, Environment, MixedEnvironment, adversarial, load_environment
from deepgym.async_core import AsyncDeepGym
from deepgym.integrations.reward import AsyncRewardFunction, RewardFunction
from deepgym.integrations.trl import make_trl_reward_fn
from deepgym.integrations.verl import extract_code, make_verl_compute_score, make_verl_reward_fn
from deepgym.qa.difficulty import difficulty_check
from deepgym.traces import completion
from tests.single_turn_support import single_turn
from tests.test_integrations import _post
from tests.test_qa import _client

LCS = load_environment('longest_common_subsequence')
COINS = load_environment('coin_change')
MIXED = MixedEnvironment(environments=[(LCS, 1.0), (COINS, 1.0)])
SOLUTION = LCS.reference_solution
TESTS = (
    "assert longest_common_subsequence('abcde', 'ace') == 3\n"
    "assert longest_common_subsequence('abc', 'def') == 0\n"
)
PYTEST_STYLE = (
    'def test_longest_common_subsequence():\n'
    "    assert longest_common_subsequence('abcde', 'ace') == 3\n"
)
NAIVE = 'def longest_common_subsequence(text1, text2):\n    return 0\n'
METHOD = (
    'class Solution:\n    def longest_common_subsequence(self, text1, text2):\n        return 0\n'
)
HELPER = 'def lcs_table(text1, text2):\n    return [[0] * (len(text2) + 1) for _ in text1]\n'
IMPORT_FIRST = f'from functools import cache\n\n\n{SOLUTION}'
DECORATED = f'from functools import cache\n\n\n@cache\n{SOLUTION}'
RENAMED = str(SOLUTION).replace('def longest_common_subsequence(', 'def _lcs(', 1)
ALIAS = f'{RENAMED}\n\nlongest_common_subsequence = _lcs\n'
ANNOTATED = f'{RENAMED}\n\nlongest_common_subsequence: object = _lcs\n'
UNPACKED = f'{RENAMED}\n\nlcs, longest_common_subsequence = _lcs, _lcs\n'
IN_A_STRING = f'NAIVE = """\n{NAIVE}"""\n\n{TESTS}'
SIGNATURE = 'def longest_common_subsequence(text1: str, text2: str) -> int:\n'
STORED = (
    'results = {}\n'
    "results[longest_common_subsequence.__name__] = longest_common_subsequence('abc', 'abd')\n"
    "assert results['longest_common_subsequence'] == 2\n"
)
CODEC = Environment(
    task='Write `encode(text)` and `decode(text)` with the given `shift()`.',
    verifier_code=(
        'from deepgym_solution import load_solution\n'
        'sol = load_solution(solution_path)\n'
        "return float(sol.decode(sol.encode('ab')) == 'ab')\n"
    ),
)
ENCODE = 'def encode(text):\n    return text[::-1]\n'
DECODE = 'def decode(text):\n    return text[::-1]\n'


def fenced(*blocks: str) -> str:
    """An answer with each of *blocks* in a fenced code block, a heading between them."""
    return 'Here is my answer.\n\n' + '\n## Tests\n\n'.join(f'```python\n{b}```\n' for b in blocks)


def _calls(name: str) -> str:
    """A verifier that calls *name* on the solution."""
    return (
        'from deepgym_solution import load_solution\n'
        'sol = load_solution(solution_path)\n'
        f'return float(sol.{name}(1) == 1)\n'
    )


def _async_reward(_: DeepGym, text: str) -> float | None:
    """AsyncRewardFunction's score for *text*, graded locally."""
    return asyncio.run(AsyncRewardFunction(LCS, AsyncDeepGym(mode='local'))([text]))[0]


def _difficulty(dg: DeepGym, text: str) -> float:
    """1.0 when the QA difficulty probe solves LCS with one sample that says *text*."""
    details = difficulty_check(LCS, dg, _client([text], []), samples=1).details
    return float('pass@1=1.00' in details)


@pytest.mark.parametrize(
    'score',
    [
        lambda dg, text: make_verl_compute_score(LCS, dg)('ds', text)['score'],
        lambda dg, text: make_verl_reward_fn(LCS, dg)({'responses': [text]})[0],
        lambda dg, text: make_trl_reward_fn(LCS, dg)(completions=[text])[0],
        lambda dg, text: RewardFunction(LCS, dg)([[{'role': 'assistant', 'content': text}]])[0],
        _async_reward,
        lambda dg, text: _post(LCS, dg, {'prompts': ['p'], 'outputs': [text]})['rewards'][0],
        lambda dg, text: single_turn(dg, LCS, text)[1].score,
        _difficulty,
        lambda dg, text: make_trl_reward_fn(MIXED, dg)(completions=[text], env_name=[LCS.name])[0],
        lambda dg, text: RewardFunction(MIXED, dg)([text], env_name=[LCS.name])[0],
    ],
    ids=[
        'verl',
        'verl batch',
        'trl',
        'RewardFunction',
        'AsyncRewardFunction',
        'openrlhf',
        'single-turn harness',
        'QA difficulty',
        'trl over a MixedEnvironment',
        'RewardFunction over a MixedEnvironment',
    ],
)
def test_a_solution_followed_by_a_block_of_tests_scores_on_the_solution(
    score: Callable[[DeepGym, str], float | None],
) -> None:
    """The live failure: a correct solution, then a block of asserts that call it. Grading
    the last block ran the asserts alone (a NameError), so the right answer scored 0."""
    assert score(DeepGym(mode='local'), fenced(SOLUTION, TESTS)) == 1.0


def test_each_row_of_a_mixed_batch_picks_its_block_with_its_own_environment() -> None:
    """A MixedEnvironment's verifier calls nothing: each row is routed to its child first."""
    lcs = fenced(SOLUTION, TESTS)
    coins = fenced(str(COINS.reference_solution), 'assert coin_change([1, 2, 5], 11) == 3\n')
    reward_fn = make_trl_reward_fn(MIXED, DeepGym(mode='local'))

    scores = reward_fn(completions=[lcs, coins], env_name=[LCS.name, COINS.name])

    assert scores == [1.0, 1.0]


@pytest.mark.parametrize(
    ('text', 'graded'),
    [
        (fenced(SOLUTION, TESTS), SOLUTION),
        (fenced(SOLUTION, TESTS) + '<|im_end|>\n', SOLUTION),
        (fenced(SOLUTION, NAIVE), NAIVE),
        (fenced(NAIVE, SOLUTION, TESTS), SOLUTION),
        (fenced(HELPER, SOLUTION, TESTS), SOLUTION),
        (fenced(TESTS), TESTS),
        (fenced(SOLUTION), SOLUTION),
        (SOLUTION, SOLUTION),
        (fenced('import sys\n', TESTS), TESTS),
        (fenced(SOLUTION, PYTEST_STYLE), SOLUTION),
        (fenced(SOLUTION, f'from solution import longest_common_subsequence\n{TESTS}'), SOLUTION),
        (fenced(SOLUTION, METHOD), SOLUTION),
        (fenced(f'async {NAIVE}', TESTS), f'async {NAIVE}'),
        (fenced(IMPORT_FIRST, TESTS), IMPORT_FIRST),
        (fenced(DECORATED, TESTS), DECORATED),
        (fenced(NAIVE, ALIAS), ALIAS),
        (fenced(NAIVE, ANNOTATED), ANNOTATED),
        (fenced(NAIVE, UNPACKED), UNPACKED),
        (fenced(SOLUTION, f'longest_common_subsequence: object\n{TESTS}'), SOLUTION),
        (fenced(SOLUTION, IN_A_STRING), SOLUTION),
        (fenced(SOLUTION, SIGNATURE), SOLUTION),
        (fenced(SOLUTION, '-' * 10_000 + '1\n'), SOLUTION),
        (fenced(SOLUTION, 'a' + '.b' * 100_000 + '\n'), SOLUTION),
        (fenced(SOLUTION, 'x = "\ud800"\n'), SOLUTION),
        (fenced(SOLUTION, STORED), SOLUTION),
        (fenced(SOLUTION, f'longest_common_subsequence.calls = 0\n{TESTS}'), SOLUTION),
    ],
    ids=[
        'tests-after-the-solution',
        'special-tokens-at-the-end',
        'both-define-it-last-wins',
        'last-of-three-that-defines-it',
        'a-helper-defined-first',
        'one-block-whatever-it-holds',
        'one-block-that-defines-it',
        'no-block-whole-reply',
        'none-defines-it-last-block',
        'test-function-named-after-it',
        'import-of-it',
        'method-of-that-name-in-a-class',
        'async-def-defines-it',
        'starts-with-an-import',
        'decorated-definition',
        'alias-of-another-function',
        'annotated-assignment',
        'name-in-a-tuple-target',
        'annotation-without-a-value',
        'def-inside-a-string',
        'signature-without-a-body-does-not-parse',
        'too-deep-to-parse',
        'too-deep-for-a-tree',
        'lone-surrogate',
        'name-read-in-a-store-target',
        'attribute-of-it-assigned',
    ],
)
def test_the_last_block_that_defines_what_the_verifier_calls_is_graded(
    text: str, graded: str
) -> None:
    assert extract_code(text, LCS) == graded


@pytest.mark.parametrize(
    ('text', 'graded'),
    [
        (fenced(ENCODE + DECODE, DECODE), ENCODE + DECODE),
        (fenced(ENCODE + DECODE, ENCODE), ENCODE + DECODE),
        (fenced(ENCODE, DECODE, 'assert True\n'), DECODE),
    ],
    ids=['then-decode-alone', 'then-encode-alone', 'none-defines-both'],
)
def test_the_last_block_that_defines_every_name_the_verifier_calls_is_graded(
    text: str, graded: str
) -> None:
    """Else the last that defines one of them. The task's `shift()` is not called."""
    assert extract_code(text, CODEC) == graded


def test_the_block_is_the_same_where_pythons_parser_trips(parser_trips: list[str]) -> None:
    blocks = [SOLUTION.strip(), TESTS.strip()]
    reply = '\n'.join(f'```python\n{block}\n```' for block in blocks)
    assert extract_code(reply, LCS).strip() == blocks[0]
    assert len(parser_trips) >= len(blocks)


def test_a_class_the_verifier_calls_counts_as_defined() -> None:
    env = Environment(
        task='Write `Counter(start)` with `.add()`.',
        verifier_code=(
            'from deepgym_solution import load_solution\n'
            'sol = load_solution(solution_path)\n'
            'return 1.0 if sol.Counter(1).add() == 2 else 0.0\n'
        ),
    )
    counter = 'class Counter:\n    def __init__(self, start):\n        self.n = start\n'
    based = counter.replace('class Counter:', 'class Counter(object):')
    broken = 'class Counter:\n    def add(self):\n        return (\n'  # no Python parses it

    assert extract_code(fenced(counter, 'assert Counter(1).add() == 2\n'), env) == counter
    assert extract_code(fenced(based, 'assert Counter(1).add() == 2\n'), env) == based
    assert extract_code(fenced(counter, broken), env) == broken


@pytest.mark.parametrize(
    'verifier',
    [
        'return 1.0\n',
        "sol = load_solution(solution_path)\nreturn sol.longest_common_subsequence('\ud800')\n",
    ],
    ids=['script', 'does-not-parse'],
)
def test_a_verifier_that_calls_nothing_grades_the_last_block_as_before(verifier: str) -> None:
    """A script or a patch answer: the verifier reaches no function on the solution. Nor
    does one that doesn't parse as Python (a lone surrogate), whatever it would call."""
    env = Environment(task='Print 4.', verifier_code=verifier)

    assert extract_code(fenced(SOLUTION, TESTS), env) == TESTS


def test_an_answer_to_a_verifier_that_cannot_be_read_still_has_no_verdict(
    tmp_path: Path,
) -> None:
    """Choosing a block reads the verifier; a missing one is a setup failure, not a crash."""
    missing = Environment(task='t', verifier_path=tmp_path / 'verifier.py')

    reward_fn = make_trl_reward_fn(missing, DeepGym(mode='local'))

    assert reward_fn(completions=[fenced(SOLUTION, TESTS)]) == [None]
    assert extract_code(fenced(SOLUTION, TESTS), missing) == TESTS  # the last block, as before


def test_a_batch_of_answers_parses_each_verifier_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each answer asks for the names its verifier calls; only the first answer to each
    verifier parses it, also when the rows of a mixed batch take turns between two."""
    names = ('parsed_once', 'parsed_once_too')
    envs = [Environment(task='t', verifier_code=_calls(name)) for name in names]
    answers = [f'def {name}(x):\n    return x\n' for name in names]
    parsed: list[str] = []
    parse = adversarial._parse
    monkeypatch.setattr(adversarial, '_parse', lambda text: parsed.append(text) or parse(text))

    graded = [
        extract_code(fenced(answer, TESTS), env)
        for _ in range(3)
        for env, answer in zip(envs, answers, strict=True)
    ]

    assert graded == answers * 3
    assert len(parsed) == 2


def test_a_verifier_edited_on_disk_is_read_again(tmp_path: Path) -> None:
    """A process that keeps running (DeepGym, a builder) grades with the verifier as it is."""
    verifier = tmp_path / 'verifier.py'
    env = Environment(task='t', verifier_path=verifier)
    first, second = 'def first(x):\n    return x\n', 'def second(x):\n    return x\n'

    verifier.write_text(_calls('first'))
    assert extract_code(fenced(first, second), env) == first
    assert 'defines `first`, or' in completion.single_turn_prompt(env)

    verifier.write_text(_calls('second'))
    assert extract_code(fenced(first, second), env) == second
    assert 'defines `second`, or' in completion.single_turn_prompt(env)
