"""Fences in the answer itself: in its code, or in the lines that its patch changes or shows."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from deepgym import Environment
from deepgym.benchmark_envs import PatchVerifier
from deepgym.cybergym_artifacts import extract_patch
from deepgym.integrations.reward import RewardFunction
from deepgym.integrations.verl import extract_code
from tests.linear_time import assert_linear_time

_CALLS = Environment(
    task='Write f.',
    verifier_code=(
        'from deepgym_solution import load_solution\n'
        "return float(load_solution(solution_path).f('a') == 'a')\n"
    ),
)
_README = '# Title\n\nUse it:\n\n```python\nf(1)\n```\n\nOr:\n\n```\nrun\n```\n'
_PATCHES = Environment(
    task='Send a patch.',
    verifier_code=(
        'from pathlib import Path\n'
        'from deepgym_solution import apply_patch\n'
        f'files = {{"README.md": {_README!r}}}\n'
        'after = apply_patch(Path(solution_path).read_text(), files)["README.md"]\n'
        'return float("f(2)" in after)\n'
    ),
)
_CODES = {
    'an example in a docstring': (
        'def f(text):\n    """Give it back.\n\n    ```python\n    f("a")\n    ```\n    """\n'
        '    return text\n'
    ),
    'without a language': (
        'def f(text):\n    """Return it.\n\n    ```\n    f(1)\n    ```\n    """\n    return text\n'
    ),
    'a string': (
        "def f(text):\n    # It's in a fence.\n"
        '    text = text.removeprefix("```")\n    return text\n'
    ),
    'inside a word': 'def f(text):\n    return text.replace("b```c", "")\n',
    'a text at the margin': 'ASK = """\n```c\n{}\n```\n"""\n\n\ndef f(text):\n    return text\n',
    'the start of a text': 'ASK = """```\n{}\n```"""\n\n\ndef f(text):\n    return text\n',
    'a comment': 'def f(text):\n    # ```\n    # f("a")\n    # ```\n    return text\n',
    'without spaces': 'def f(text):\n    #```\n    #f("a")\n    #```\n    return text\n',
}
_HEAD = '--- a/README.md\n+++ b/README.md\n'
_PATCH = {
    'one block': f'{_HEAD}@@ -5,3 +5,3 @@\n ```python\n-f(1)\n+f(2)\n ```\n',
    'two blocks': (
        f'{_HEAD}@@ -4,10 +4,10 @@\n \n ```python\n-f(1)\n+f(2)\n'
        ' ```\n \n Or:\n \n ```\n run\n ```\n'
    ),
    'a new block': f'{_HEAD}@@ -9 +9,5 @@\n-Or:\n+Or f(2):\n+\n+```\n+f(3)\n+```\n',
    'a string': f'{_HEAD}@@ -13 +13 @@\n-```\n+f(2, "```")\n',
    'two hunks': (
        f'{_HEAD}@@ -5,3 +5,3 @@\n ```python\n-f(1)\n+f(2)\n ```\n'
        '@@ -11,3 +11,3 @@\n ```\n-run\n+run f(2)\n ```\n'
    ),
    'a blank line behind the names': f'{_HEAD}\n@@ -5,3 +5,3 @@\n ```python\n-f(1)\n+f(2)\n ```\n',
    'four backticks': f'{_HEAD}@@ -5,3 +5,3 @@\n ````python\n-f(1)\n+f(2)\n ````\n',
}
_NEXT_FILE = {
    'git': 'diff --git a/b.md b/b.md\n--- a/b.md\n+++ b/b.md\n@@ -1 +1 @@\n-```\n+~~~\n',
    'svn': 'Index: b.md\n=====\n--- b.md\n+++ b.md\n@@ -1 +1 @@\n-```\n+~~~\n',
}
_EXTRACT = {
    'a reward function': lambda reply: extract_code(reply, _PATCHES),
    'a repository': PatchVerifier.extract_patch,
    'CyberGym': extract_patch,
}


def _each(cases: dict[str, object], name: str) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(name, list(cases.values()), ids=list(cases))


@_each(_CODES, 'code')
@pytest.mark.parametrize(
    'around',
    [
        '{}',
        "It's here:\n\n{}\nThat is all.\n",
        '```bash\npytest\n```\n\n{}',
        '{}\nTry it:\n\n```python\nprint(f("a"))\n```\n',
        '```python\ndef f(text):\n    return 0\n```\n\nBetter:\n\n{}',
    ],
)
def test_code_is_whole_whatever_fences_it_holds(code: str, around: str) -> None:
    assert extract_code(around.replace('{}', f'```python\n{code}```\n'), _CALLS) == code


@_each(_CODES, 'code')
def test_a_program_without_a_block_is_whole(code: str) -> None:
    assert extract_code(code, _CALLS) == code


def test_a_block_in_a_string_still_counts() -> None:
    """The text around it is graded only if that alone defines what the verifier calls."""
    code = _CODES['a comment']
    quoted = f'"""\n```python\n{code}```\n"""\n'
    assert extract_code(quoted, _CALLS) == code
    assert extract_code(f'{quoted}\n\ndef f(text):\n    return 0\n', _CALLS) == code
    reads_text = Environment(task='t', verifier_code='return 1.0')
    assert extract_code('TEXT = """\n```\n4\n```\n"""\n', reads_text) == '4\n'


def test_an_answer_in_two_blocks_is_not_put_together() -> None:
    calls_both = Environment(
        task='Write f and g.', verifier_code=f'{_CALLS.verifier_code}load_solution("").g()\n'
    )
    f, g = 'def f(text):\n    return text\n', 'def g():\n    return 1\n'
    assert extract_code(f"It's both:\n\n```\n{f}```\n\n```\n{g}```\n", calls_both) == g


@pytest.mark.parametrize(
    'block', ['x = 1  # a```', "It's a ``` in a text\n", 'x = """\n```', '# ```\nx = 1\n', 'x\n']
)
def test_without_proof_a_block_ends_at_the_next_fence(block: str) -> None:
    found = extract_code(f'```\n{block}```\n', _CALLS)
    assert found == block.partition('```')[0]


@pytest.mark.parametrize('fence', ['\n```\n', '\n   ```\n', '\n``` in\n', 'y```\n', 'y``` in\n'])
def test_a_fence_that_looks_like_the_end_of_a_block_is_it(fence: str) -> None:
    found = extract_code(f'```\nx = """{fence}"""\n```\n', _CALLS)
    assert found.rstrip() == f'x = """{fence.partition("```")[0]}'.rstrip()


@pytest.mark.parametrize('end', ['\n```\n', '```\n', '``` Done.\n'])
@pytest.mark.parametrize('part', ['    """\n    return 0', 'def f(text):\n    """Not whole.'])
@pytest.mark.parametrize(
    'around',
    [
        '{part}\n{answer}',
        '{part}\nIts closing `"""` is missing:\n\n{answer}',
        '{part}\n{answer}\nNow it has a closing `"""`.\n',
        '{part}\nor\n\n{part}\n{answer}',
    ],
)
def test_a_block_with_one_end_of_a_docstring_takes_in_no_other(
    part: str, end: str, around: str
) -> None:
    code = _CODES['an example in a docstring']
    reply = around.format(part=f'```python\n{part}{end}', answer=f'```python\n{code}```\n')
    assert extract_code(reply, _CALLS) == code


@pytest.mark.parametrize('end', ['\n```\n', '```\n', '\n     ```\n'])
def test_two_patches_with_one_end_of_a_docstring_stay_two(end: str) -> None:
    head = '--- a/x.py\n+++ b/x.py\n@@ -2,3 +2,3 @@\n     Add.\n     """\n-    return 0\n'
    wrong, right = (f'{head}+    return {n}' for n in (1, 2))
    reply = f'```diff\n{wrong}{end}\nBetter:\n\n```diff\n{right}\n```\n'
    assert extract_code(reply, _PATCHES) == f'{right}\n'
    without_end = f'```diff\n{right}\n```diff\n{wrong}\n```\n'
    assert extract_code(without_end, _PATCHES) == f'{right}\n'


@_each(_EXTRACT, 'extract')
@_each(_PATCH, 'patch')
@pytest.mark.parametrize(
    'around',
    [
        '{}',
        '```diff\n{}```',
        '```\n{}``` \n',
        '````diff\n{}````\n',
        '```\nIt fails.\n```\n\n````diff\n{}`````\r\n',
        'Fix:\n\n```patch\n{}```\nSo.',
        'At\n@@ -1,9 +1,9 @@\n\n   ```diff\n{}```\n',
    ],
)
def test_a_patch_is_whole_whatever_fences_it_holds(
    extract: Callable[[str], str], patch: str, around: str
) -> None:
    assert extract(around.format(patch)) == patch


@_each(_EXTRACT, 'extract')
@_each(_NEXT_FILE, 'more')
@pytest.mark.parametrize('around', ['{}', '```diff\n{}```\n'])
def test_a_patch_of_two_files_is_whole(
    extract: Callable[[str], str], more: str, around: str
) -> None:
    first = 'diff --git a/README.md b/README.md\n' if more == _NEXT_FILE['git'] else ''
    patch = f'{first}{_PATCH["one block"]}{more}'
    assert extract(around.format(patch)) == patch


@_each(_EXTRACT, 'extract')
def test_a_patch_with_the_line_ends_of_windows_is_whole(extract: Callable[[str], str]) -> None:
    """Its blank lines have lost their space, too."""
    patch = _PATCH['two blocks'].replace('\n \n', '\n\n').replace('\n', '\r\n')
    assert extract(f'```diff\n{patch}```\n') == patch


@_each(_EXTRACT, 'extract')
@pytest.mark.parametrize(
    ('counts', 'lines'),
    [
        *((n, ' \n ```python\n-f(1)\n+f(2)\n ```\n \n Or:\n') for n in ('4,6', '4,2', '4,60', '4')),
        *((n, '-Or:\n+Or f(2):\n+\n+```\n+f(3)\n+```\n') for n in ('9,3', '9,7')),
        ('5,2', _PATCH['two hunks'].partition(' @@\n')[2]),
    ],
)
def test_a_patch_is_whole_if_its_header_counts_wrong(
    extract: Callable[[str], str], counts: str, lines: str
) -> None:
    patch = f'{_HEAD}@@ -{counts} +{counts} @@\n{lines}'
    assert extract(f'```diff\n{patch}```\n') == patch


@_each(_EXTRACT, 'extract')
@pytest.mark.parametrize('front', ['', '```bash\npytest\n```\n\n'])
def test_a_patch_in_a_block_without_an_end_has_all_the_rest(
    extract: Callable[[str], str], front: str
) -> None:
    patch = f'{_HEAD}@@ -5,5 +5,5 @@\n ```python\n-f(1)\n+f(2)\n ```\n \n Or:\n'
    assert extract(f'{front}```diff\n{patch}') == patch


@_each(_EXTRACT, 'extract')
@pytest.mark.parametrize('front', ['', 'In a ```diff block:\n\n', '````\nIt fails.\n````\n\n'])
@pytest.mark.parametrize(
    ('lines', 'end'),
    [
        *((2, end) for end in ('```', '``` Done.', '\n  ```\nDone.', '\n```\n', '```\n```\n')),
        *((2, f'```\n{more}') for more in ('- a\n- b\n', '\n- Run:\n\n```\npytest\n```\n')),
        *((3, end) for end in ('```\n', '\n ```\n```bash\npytest\n```\n')),  # one too many
        (3, '\n  ```\n````\nOK.\n````\n'),  # and a longer fence, which opens the next block
    ],
)
def test_a_patch_still_ends_at_any_fence_behind_it(
    extract: Callable[[str], str], front: str, lines: int, end: str
) -> None:
    patch = f'{_HEAD}@@ -5,{lines} +5,{lines} @@\n ```python\n-f(1)\n+f(2)'
    assert extract(f'{front}```diff\n{patch}{end}').strip() == patch


@pytest.mark.parametrize(
    'front', ['', 'So:\n\n', '```\nIt fails.\n```\n\n', '```python\nf(1)\n```\n\nThe fix:\n\n']
)
@pytest.mark.parametrize('behind', ['', '\nOK.', '\n\nTry it:\n\n```python\nprint("ok")\n```\n'])
@_each(_PATCH, 'patch')
def test_every_reader_finds_the_same_patch(patch: str, front: str, behind: str) -> None:
    reply = f'{front}```diff\n{patch}```{behind}'
    assert {name: extract(reply) for name, extract in _EXTRACT.items()} == dict.fromkeys(
        _EXTRACT, patch
    )


@_each(_PATCH, 'patch')
def test_the_fence_that_ends_a_patch_alone_opens_no_block(patch: str) -> None:
    last = _PATCH['a new block']
    assert extract_code(f'{patch}\nBetter:\n\n```diff\n{last}```\n', _PATCHES) == last


@pytest.mark.parametrize('odd', ['\r', '\0', '\ud800', '\r\n', '\u2028'])
def test_odd_characters_stop_no_reader(odd: str) -> None:
    for text in (_PATCH['one block'], _CODES['a string']):
        for reply in (f'```diff\n{text}```', text):
            for extract in _EXTRACT.values():
                extract(reply.replace('\n', odd))
                extract(reply.replace('f', odd))


@pytest.mark.parametrize(
    'long',
    [
        lambda n: '    ```\n\\"""\n' * n,
        lambda n: "```\n'''\n" * n,
        lambda n: '```\n"""' + '```\n' * n,
        lambda n: '```python\n' + '"""\\' * n,
        lambda n: '```python\n' + "'\\'" * n,
        lambda n: f'```diff\n{_HEAD}' + '@@ -1 +1 @@\n' * n,
        lambda n: f'```diff\n{_HEAD}' + '@@ -1,999999999 +1 @@\n\n\n ```\n' * n,
        lambda n: f'```diff\n{_HEAD}@@ -1,{"9" * 100 * n} +1 @@\n ```\n```\n',
    ],
)
def test_the_time_for_an_answer_grows_with_its_length(long: Callable[[int], str]) -> None:
    def read(reply: str) -> None:
        for extract in _EXTRACT.values():
            extract(reply)

    assert_linear_time(read, long(1_000), long(16_000))


def test_a_right_answer_with_a_fence_in_it_scores_in_full() -> None:
    code, patch = _CODES['a string'], _PATCH['one block']
    assert RewardFunction(_CALLS)([f'```python\n{code}```']) == [1.0]
    replies = [f'```diff\n{patch}```', patch, f'So:\n\n{patch}\n```\nrun\n```\n']
    assert RewardFunction(_PATCHES)(replies) == [1.0, 1.0, 1.0]
