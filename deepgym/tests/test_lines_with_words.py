"""Where other text stands on a line too, a name and its value are looked for only if the line has a
word that a name for a secret can have. What was found without that step is found with it."""

import json
import random
import re

import pytest

from deepgym import secret_finding
from deepgym.json_redaction import redact_run
from deepgym.named_values import lines_with
from deepgym.secret_finding import MARK, secret_values

KEY = 'q7kz3mvn2xw8trp4'
WORDS = secret_finding._WORDS


def _in_the_middle(name: str) -> bool:
    return secret_values([f'then open({name}="{KEY}", slow)']) == {KEY}


@pytest.mark.parametrize(
    'name',
    'GITHUB_PAT githubPATValue myPAT2 dbPassEdge MOTDEPASSEDeLaBase passedKey bypassed_token'
    ' contraseña lösenord hasło miHaslo mi_has-o db_pw'.split(),
)
def test_a_name_for_a_secret_is_found_in_the_middle_of_a_line(name: str) -> None:
    assert _in_the_middle(name)


def test_a_name_says_the_same_on_a_line_of_its_own_and_in_the_middle_of_one() -> None:
    # Made from the pieces of the pattern for such names, so a word added there is tried here.
    pieces = [*re.findall('[A-Za-z]+', secret_finding._SECRET_NAME.pattern), 'edge', 'ñ', 'ł', '7']
    rng = random.Random(818)
    said = 0
    for _ in range(4000):
        some = rng.choices(pieces, k=rng.randint(1, 3))
        spelled = [rng.choice((str, str.upper, str.title))(piece) for piece in some]
        name = 'x' + rng.choice(('', '_', '-', '.')).join(spelled)
        alone = secret_values([f'{name}="{KEY}"']) == {KEY}
        assert _in_the_middle(name) is alone, name
        said += alone
    assert said > 1000


@pytest.mark.parametrize(
    'text',
    [
        f'authorization\n\n:\n \t\n"Basic\n\n\n{KEY}',
        f'authorization:\nthe door\nauthorization\n=\nBasic\n{KEY}',
        f'see https://example.org\nBearer\n\n{KEY}\nand more',
        f'{"İ" * 40}\nthen open(token="{KEY}")\n{"x" * 90}',  # small, it is two letters
        f'then open(token="{KEY}")',
        f'\n\nthen open(token="{KEY}")\n\n',
        f'then set key: `{KEY}" and go',
        f'then set key: `{KEY}" and\n\ngo to `the door`\nwith ${{HOME}} and a key',
        f'Set-Cookıe: door={KEY}',
        f'authorızatıon: basic {KEY}',
    ],
)
def test_the_lines_that_are_read_are_whole_and_enough(text: str) -> None:
    assert secret_values([text]) == {KEY}


@pytest.mark.parametrize('end', ['`;', ''], ids=['whole', 'cut off'])
def test_a_string_that_goes_on_over_lines_is_no_value(end: str) -> None:
    assert secret_values([f'const key = `{KEY}" and\n\nthe door ${{number}}{end}']) == set()


def test_ordinary_lines_are_left_out() -> None:
    kept = ['set TOKEN=a', 'curl -b a=b', 'IDENTIFIED BY', 'Cookie: a=b']
    left_out = [
        'tests/test_doors.py::test_knock PASSED [ 12%]',
        '12 passed in 0.31s',
        'def open(door: Door) -> None:',
        'tar -c doors-big.txt',
    ]
    lines = [line for pair in zip(left_out, kept, strict=True) for line in pair]
    assert lines_with(WORDS, '\n'.join(lines)).splitlines() == kept


def test_at_the_end_of_a_run_no_text_is_searched_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    searched: list[str] = []

    def named_values(
        text: str, words: re.Pattern[str], *, joined: bool
    ) -> list[secret_finding.NamedValue]:
        searched.append(text)
        return [*values(text, words, joined=joined)]

    values = secret_finding.named_values
    monkeypatch.setattr(secret_finding, 'named_values', named_values)
    raw = [{'type': 'result', 'content': text} for text in ('one door', f'token={KEY} two', 'two')]
    events = json.loads(json.dumps(raw))
    output, _ = redact_run(events, raw, {0, 2}, (), '\n'.join(map(json.dumps, raw)))
    assert output.count(MARK) == 1 and events[1]['content'] == f'token={MARK} two'
    # What holds a mark is read again on purpose, for what was glued to a hidden value.
    unmarked = [text for text in searched if MARK not in text]
    assert len(unmarked) == len({*unmarked}) > 5
