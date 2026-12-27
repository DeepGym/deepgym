"""Which names say that the value beside them is a secret: the words for one, and where in a name
they stand. What the value has to be is for :mod:`deepgym.secret_finding` to say."""

from __future__ import annotations

import re

from deepgym.named_values import FORM_WORDS
from deepgym.random_keys import WORD, random_key

# Where a word starts in a name: db_pw, dbPw, but not in enclave.
_START = r'(?-i:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))'
# The words for a password, in other languages too, and with `_` for the letter that is not in a-z
# (see WORD). The last ones stand inside other words as well.
_PASSWORD = (
    r'pass(?:w(?:or)?d|phrase|code)?|pwd|passwort|kennwort|contrase[nñ_]a|mot[_.-]?de[_.-]?passe'
    r'|wachtwoord|passord|l[oö_]senord|adgangskode|salasana'
    rf'|{_START}(?:clave|has[lł_]o|heslo|parola|senha)'
)
# A personal access token goes by PAT.
_SECRET = rf'{_PASSWORD}|secrets?|token|credentials?|auth(?:orization)?|(?-i:_PAT)'
# A name, its words joined with `_`, with one that ends in KEY, TOKEN, SECRET, PASS, PASSWD, PWD and
# so on, or that is PW.
_SECRET_NAME = re.compile(rf'(?i)(?:keys?|tokens|{_SECRET}|{_START}pw)(?:$|_)')
# Every such name has one of these in it (see lines_with).
_WORDS = re.compile(
    'adgangskode|auth|clave|contrase|credential|heslo|kennwort|key|parola|pass|pw|salasana|secret'
    rf'|senha|senord|token|wachtwoord|has[^a-z0-9\s]*o|haslo|\0|{FORM_WORDS}'
)
_ERROR = re.compile(r'[a-z](?:Error|Exception)$')  # KeyError: 'orders'
# A name under which plain words can be a credential too: one with a word for a secret in it,
# unless it is about one, as `token_type` is. Under any other, such as
# `cache_key` or `max_tokens`, words are only words.
_SECRETS = (
    rf'(?:{_SECRET}|(?<=_)pw|(?-i:^PW)'
    r'|(?:access|admin|api|app|auth|backup|client|crypto?|(?:de|en)crypt(?:ion)?|deploy'
    r'|hmac|jwt|licen[cs]e|master|mfa|otp|pairing|pass|private|psk|recovery|salt|secret'
    r'|secur(?:e|ity)|session|shared|signing|ssh|totp|unseal|vault|webhook|wifi|wpa)_?keys?)'
)
_FOR_SECRET = re.compile(rf'(?i){_SECRETS}(?:_|$)')
_ABOUT = re.compile(r'(?i)_(?:count|endpoint|file|header|id|method|name|path|type|ur[il])s?$')
# In the middle of a line much more is about a secret, `token_type_hint`: there the word for one is
# the last in the name, but for a number or a word for its value, or is one for a password.
_ENDS_FOR_SECRET = re.compile(
    rf'(?i){_SECRETS}(?:_(?:\d+|bytes|str(?:ing)?|value))?$|(?:{_PASSWORD}|{_START}pw)(?:_|$)'
)
_LAST_FOR_SECRET = re.compile(rf'(?i){_SECRETS}(?:_\d+)?$')
_FOR_PASSWORD = re.compile(rf'(?i){_PASSWORD}|pw')
# What asks for the next part of a list. In the files of AWS the last two hold the name of that:
# `"input_token": "NextToken"`.
_OF_A_LIST = re.compile(
    r'(?i)(?:\w+_)?(?:cursor|marker)$'
    r'|(?:(?:next|prev(?:ious)?|(?:new_)?start)_)?(?:continuation|page|pagination|paging)_token$'
    r'|(?:next|next_sync|starting|input|output)_token$'
)
# A page of Facebook has a token too. That one is a secret, and long.
_OF_FACEBOOK = re.compile(r'EAA[A-Za-z0-9]{80}')
# SecretStr and SecretBytes are the types of pydantic for one.
_ENDS_IN_ONE = re.compile(rf'(?i)(?:^|_)(?:{_SECRET}|tokens|keys?|pw|secret_(?:str|bytes))$')


def _joined(name: str) -> str:
    return '_'.join(WORD.findall(name))


def _for_secret(name: str) -> bool:
    name = _joined(name)
    return _FOR_SECRET.search(name) is not None and not _ABOUT.search(name)


def asks_for_more(name: str, value: str) -> bool:
    """Whether *value* asks for the next part of a list, by its *name*: nextPageToken, end_cursor.
    In capitals that can be a setting of the environment, and a secret: PAGE_TOKEN."""
    if name.isupper() or not name.lower().endswith(('cursor', 'marker', 'token')):  # most names
        return False
    return bool(_OF_A_LIST.match(_joined(name))) and not _OF_FACEBOOK.match(value)


def tells_a_secret(name: str, text: str) -> bool:
    """Whether the *text* under *name* in JSON can be a secret by what the name says, or is one of
    the two in `{"name": "API_KEY", "value": "..."}`. A field called `key` or `sort_key` is about
    data here, as in the arguments of a tool, and what `token` alone holds can be the word of a
    parser or a model: only a random key is one."""
    if name in ('token', 'Token'):
        return random_key(text)
    if name.endswith(('value', 'Value')):
        return True
    if name.endswith(('name', 'Name', 'key', 'Key')) and _for_secret(text):
        return True
    low = name.lower()
    if 'PAT' not in name and not _WORDS.search(low):  # most names, and this costs much less
        return False
    return 'cookie' in low or _for_secret(name)
