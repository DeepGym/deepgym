"""Made-up credentials stay hidden in every form they are written in, under every name for one."""

import random
import re
from collections.abc import Iterable
from itertools import product

import pytest

from deepgym.redaction import redact_text
from tests.made_up_credentials import (
    FORMS,
    KINDS,
    NAMELESS_FORMS,
    NAMES,
    PLAIN,
    SEED,
    SERVICES,
    UNQUOTED_FORMS,
    of,
    styles,
    values,
)


def _readable(values: Iterable[str], names: Iterable[str]) -> list[tuple[str, str, str]]:
    forms = [(form, text, r'[^\s]+') for form, text in FORMS.items()]
    forms += [(form, text, r'[^\s]+') for form, text in NAMELESS_FORMS.items()]
    forms += [(form, text, r'[\w+/=.:@%-]+') for form, text in UNQUOTED_FORMS.items()]
    return [
        (form, name, value)
        for name, value in product(names, values)
        for form, text, signs in forms
        if re.fullmatch(signs, value) and value in redact_text(text.format(n=name, v=value), ())
    ]


@pytest.mark.parametrize('kind', KINDS)
def test_a_credential_is_hidden_in_every_form_under_every_name_for_one(kind: str) -> None:
    assert _readable([*values(kind, KINDS[kind], 1)], NAMES) == []


@pytest.mark.parametrize('kind', SERVICES)
def test_what_a_service_gives_out_is_hidden_under_the_names_it_goes_by(kind: str) -> None:
    make, names = SERVICES[kind]
    assert _readable([*values(kind, make, 1)], styles(names)) == []


def test_a_random_key_is_hidden_under_a_name_that_says_little() -> None:
    """There, words are left alone, so this asks whether random letters are taken for words."""
    rng = random.Random(SEED)
    keys = [of(PLAIN, rng.randint(16, 40))(rng) for _ in range(1500)]
    names = ('signature_key', 'cache_key', 'token_id')
    readable = [
        key for key in keys for name in names if key in redact_text(f"{name} = '{key}'", ())
    ]
    assert readable == []
