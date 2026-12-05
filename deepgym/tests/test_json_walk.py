"""JSON nested deeper than Python's stack is walked, redacted and copied without a
RecursionError: a CLI event or a tool record can nest that deep and still parse."""

import sys

from pydantic import JsonValue, SecretStr

from deepgym.json_redaction import redact_json
from deepgym.json_walk import map_json
from deepgym.redaction import redactor
from deepgym.tools import HttpRoute, HttpTool, redact

SECRET = 'a-secret-value-0123'
DEPTH = sys.getrecursionlimit() * 3


def _deep(inner: JsonValue, kind: str) -> JsonValue:
    """*inner* inside DEPTH lists, or DEPTH objects under the key ``k``."""
    value = inner
    for _ in range(DEPTH):
        value = [value] if kind == 'list' else {'k': value}
    return value


def _innermost(value: JsonValue, kind: str) -> JsonValue:
    """What _deep put inside, read with a loop (comparing deep values recurses)."""
    for _ in range(DEPTH):
        value = value[0] if kind == 'list' else value['k']  # type: ignore[index,call-overload]
    return value


def test_map_json_visits_keys_and_strings_in_document_order() -> None:
    seen: list[str] = []

    def text(value: str, path: tuple[str, ...]) -> str:
        seen.append(f'{value}@{"/".join(path)}')
        return value.upper()

    def key(name: str, path: tuple[str, ...]) -> str:
        seen.append(f'key {name}@{"/".join(path)}')
        return name * 2

    copied = map_json({'a': ['x', {'b': 'y'}, 3], 'c': 'z'}, text, key)

    assert copied == {'aa': ['X', {'bb': 'Y'}, 3], 'cc': 'Z'}
    assert seen == ['key a@a', 'x@a', 'key b@a/b', 'y@a/b', 'key c@c', 'z@c']


def test_two_keys_mapped_to_one_keep_the_later_value_at_the_first_place() -> None:
    copied = map_json({'a': 1, 'b': 2, 'c': 3}, lambda value, _path: value, lambda _n, _p: 'k')
    assert copied == {'k': 3}


def test_map_json_copies_values_deeper_than_the_stack() -> None:
    for kind in ('list', 'object'):
        copied = map_json(_deep('x', kind), lambda value, _path: value.upper())
        assert _innermost(copied, kind) == 'X'


def test_redact_json_hides_a_secret_deeper_than_the_stack() -> None:
    for kind in ('list', 'object'):
        (clean,) = redact_json([_deep(f'token {SECRET}', kind)], redactor([SECRET]))
        assert SECRET not in str(_innermost(clean, kind))


def test_redact_json_matches_a_key_split_over_two_events() -> None:
    """The walk keeps the old order: each field read as one stream across events."""
    events: list[JsonValue] = [{'text': SECRET[:9]}, {'text': SECRET[9:]}]
    first, second = redact_json(events, redactor([SECRET], detect=False))
    assert SECRET[:9] not in str(first) and SECRET[9:] not in str(second)


def test_a_tool_record_deeper_than_the_stack_still_hides_the_credential() -> None:
    tool = HttpTool(
        name='api',
        description='d',
        base_url='http://127.0.0.1',
        routes=(HttpRoute(method='GET', path='/'),),
        headers={'X-Key': SecretStr(SECRET)},
    )
    record = '{"request": ' + '[' * DEPTH + f'"{SECRET}"' + ']' * DEPTH + '}'
    assert SECRET not in redact(record, [tool])
