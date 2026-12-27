"""Find the values in a text that look like credentials.

They are known token prefixes, URL passwords, Bearer and Authorization header tokens, private
keys, AWS secret access keys, and values that stand with a name (see :mod:`deepgym.named_values`)
when it says secret or, on a line of their own, they are high-entropy, unless the value is ordinary
code or words (:func:`_ordinary`). Each value found is hidden wherever a run holds it, so a word
taken for a credential makes the run hard to read; for some it is hidden beside its name only
(:func:`_hidden`). A credential that stays readable is worse: where a value can be either, it is
one. But in a sentence nearly every value is code or a word: there only a random key is one.
"""

from __future__ import annotations

import codecs
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple

from deepgym.named_values import COLOUR, FORM_WORDS, NamedValue, lines_with, named_values
from deepgym.random_keys import WORD, aws_secrets, random_key

codecs.lookup('utf-16-le')  # decoded's, loaded now for the reason literal_spans loads its own

MARK = '[REDACTED]'
# Shorter values also occur in ordinary text, so they are replaced only as written.
MIN_STREAM = 8
# A \u escape's code: a surrogate pair's two halves (one character), else one code.
U_HEX = r'[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|[0-9a-fA-F]{4}'
_ESCAPE = re.compile(rf'\\u({U_HEX})|\\([nrt"\\/])')
_ESCAPED = {'n': '\n', 'r': '\r', 't': '\t'}
_TOKEN = re.compile(
    r'(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}'
    r'|github_pat_\w{30,}|glpat-[\w-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[\w-]{35}'
    r'|(?:e2b|dtn|hf|npm)_[A-Za-z0-9]{20,}|a[ks]-[A-Za-z0-9]{22}(?![A-Za-z0-9])'
    r'|xox[abeoprs]-[A-Za-z0-9-]{10,}'
    r'|[rs]k_live_[A-Za-z0-9]{20,}'
    # A JWT. An encrypted one has five parts, and its second can be empty.
    r'|eyJ(?:(?![^A-Za-z0-9]eyJ)[\w-]){10,}\.[\w-]*\.[\w-]{10,}(?:\.[\w-]+){0,2})'
)
# Up to the first end, whatever lies between, or up to the text's: so each is read only once.
_PRIVATE_KEY = re.compile(
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:(?P<end>-----END [A-Z ]*PRIVATE KEY-----)|\Z)', re.S
)
# A URL password but the usual placeholders, or a token after Bearer or an Authorization header's
# scheme, but not the next word of a sentence about a bearer, and from the next line only what is
# long and has a digit: `scheme: bearer` stands above `bearerFormat: JWT`.
_CARRIED = re.compile(
    r'(?:(?<![A-Za-z0-9+.-])|(?<=[+-])(?<![A-Za-z0-9+.-].))'  # or after the sign of a diff
    r'[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]*:(?!(?:minioadmin|password|postgres)@)([^\s/@]+)@'
    r'|(?i:\bbearer|authorization["\']?\s*[:=]\s*["\']?\w+)'
    r'(?:[ \t]+(?!(?i:authentication|authorization|credentials?|exchanges?|requests?)\.?'
    r'(?![\w.~+/=-]))|\s+(?=[\w.~+/-]{16})(?=[A-Za-z_.~+/-]*[0-9]))([\w.~+/-]+=*)'
)
# It starts on a line with one of these and goes on over three lines at most.
_CARRIERS = re.compile('://|bearer|author')  # authorızatıon, in Turkish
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
# A key of data, in a table, a store or a cache. An id or an address under it is no secret, but any
# other value can be one: AZURE_STORAGE_KEY.
_ID = re.compile(r'(?i)[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|://')
_DATA_KEY = re.compile(
    r'(?i)(?:^|_)(?:cache|composite|file|foreign|group|hash|idempotency|info|issue|message|object'
    r'|partition|primary|project|range|routing|row|shard|sort|storage|translation|unique)_keys?$'
)
# A decimal number under a name that goes on after PASS or KEY, such as `pass_rate`, is a measure.
_GOES_ON = re.compile(r'(?i)(?:pass|keys?)[_.-](?=.)')
_DECIMAL = re.compile(r'-?\d+\.\d+(?:[eE][+-]?\d+)?')
# What stands for a value, the mark of another redaction too, is said about it in a schema or a
# message, or is only the word for one. After `your` it can have others beside it:
# your-api-key-here.
_REFERENCE = re.compile(
    r'[$<{%]|(?:\[[A-Za-z_-]+\]|\*+|process\.env\.\w+!'
    rf'|(?i:disabled|incorrect|optional|required|same-origin|undefined|(?:{_SECRET})s?'
    # What everybody can read in the documents of an image is no secret.
    r'|minioadmin|postgres'
    rf'|your(?=(?:[a-z_-]*[_-])?(?:{_SECRET}|(?:api)?key)s?(?![a-z]))[a-z_-]*))$'
)
_DOTTED = re.compile(r'[A-Za-z_]\w*(?:\.\w+)+$')
# A name of small letters, of capitals or in camelCase, createdAt too, after up to four capitals
# (OAuth) and with a short number at most (Uint8Array), or a short number and its unit (7B).
# Letters and digits at random are none. Nor are 16 letters of one case: few words are so long, and
# an app password that Google gives out is.
_NAME = re.compile(
    r'(?:[A-Z]{1,15}|[A-Z]{0,4}[a-z]{1,15}(?:\d{0,3}[A-Z][a-z]{2,14}|At|By|Id|In|Of|Or|To)*)\d{0,3}$'
    r'|\d{1,3}[A-Za-z]?$'
)
# Under a name with a word for a secret a digit is in no word, and neither are five consonants in a
# row, but for https, passphrase and nullptr: a third of random keys of 12 letters have no such
# five.
_NO_WORD = re.compile(r'(?i)[0-9]|(?!https:|ssphr|llptr)[b-df-hj-np-tv-xz]{5}')
# Such a name under which plain words can be a credential too: one with a word for a secret in it,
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
_FOR_PASSWORD = re.compile(rf'(?i){_PASSWORD}|pw')
# SecretStr and SecretBytes are the types of pydantic for one.
_ENDS_IN_ONE = re.compile(rf'(?i)(?:^|_)(?:{_SECRET}|tokens|keys?|pw|secret_(?:str|bytes))$')
# A call, an index or a tuple, whole or cut off at the end of its line.
_CALL = re.compile(r'(?:[A-Za-z_][\w.]*(?:->\w+)*)?[(\[][\w.,:;=+*/|&<>@%~()\[\]{}-]*$')
_CLOSES = {')': '(', ']': '[', '}': '{'}
# A number, alone or a short one after a word: KAFKA-15000, user:42:profile, step3.
_NUMBER = re.compile(
    r'(?<![A-Za-z0-9])[0-9]+(?![A-Za-z0-9])|(?<=[A-Za-z])[0-9]{1,3}(?![A-Za-z0-9])'
)
# In a password with brackets something may follow the last one: ab(c)d2024. In code only the name
# of a type does: []byte(text).
_GLUED = re.compile(r'[)\]}]\w')
# A word with one or a number in brackets, maple(battery) or maple[1]: a password can look so.
_BRACKETED = re.compile(r'[A-Za-z0-9]+(?:\([A-Za-z0-9]+\)|\[\d+\])$')


class Beside(NamedTuple):
    """A found value that is hidden only where *before* stands before it: its name and what is
    between the two."""

    before: str
    value: str


Found = str | Beside


def decoded(code: str) -> str:
    """The character an escape's hex *code* spells (see U_HEX), half a character alone as
    U+FFFD: as a CLI event that holds one is stored (see json_reading.whole_characters)."""
    halves = ''.join(chr(int(part, 16)) for part in code.split('\\u'))
    return halves.encode('utf-16-le', 'surrogatepass').decode('utf-16-le', 'replace')


def _high_entropy(value: str) -> bool:
    """A random-looking token: long, mixed case and digits, and not a path or URL."""
    if len(value) < 16 or ':' in value or value.startswith(('/', '~', '.')):
        return False
    if not (re.search('[a-z]', value) and re.search('[A-Z]', value) and re.search('[0-9]', value)):
        return False
    counts = Counter(value).values()
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts) >= 3.5


def _joined(name: str) -> str:
    return '_'.join(WORD.findall(name))


def _for_secret(name: str) -> bool:
    name = _joined(name)
    return _FOR_SECRET.search(name) is not None and not _ABOUT.search(name)


def _names(value: str) -> bool:
    return all(map(_NAME.match, re.findall('[A-Za-z0-9]+', value)))


def _dotted_name(value: str) -> bool:
    """config.auth.token stands for a value. A token can have a dot too, and a recovery phrase."""
    return _names(value) and len(WORD.findall(value)) < 12


def _grouped(value: str) -> bool:
    """Whether *value* is letters or digits in groups, as keys are written, with one sign between
    them (the first or the last can differ, as a prefix or a check letter)."""
    signs = {*re.findall('[_./:-]', value)}
    sizes = [len(group) for group in re.split('[_./:-]+', value.strip('_./:-'))]
    runs = (sizes, sizes[1:], sizes[:-1])
    return len(signs) == 1 and any(len(run) > 2 and len({*run}) == 1 for run in runs)


def _words(value: str) -> bool:
    """Whether *value* is names that signs join."""
    return re.fullmatch(r'[\w./:~{}<>,|%-]+', value) is not None and _names(value)


def _only_words(value: str) -> bool:
    """Whether *value* is words and nothing else: it has no digit, no random letters and not the 12
    words of a recovery phrase."""
    return _words(value) and not _NO_WORD.search(value) and len(WORD.findall(value)) < 12


def _code(value: str, cut: bool) -> bool:
    """Whether *value*, which has no quotes, is a call or an index; *cut* if a comma ends it."""
    if not _CALL.match(value):
        return False
    left_open: list[str] = []
    for at, char in enumerate(value):
        if char in '([{':
            left_open.append(char)
        elif char in _CLOSES:
            if not left_open:  # it closes a bracket of a line above, and nothing but others follow
                return all(rest in _CLOSES for rest in value[at:])
            if left_open.pop() != _CLOSES[char]:
                return False
    # Each bracket is closed, or the line ends in the middle: after a comma or right after them.
    return cut or value.endswith(''.join(left_open))


def _ordinary(given: NamedValue, value: str, named: bool) -> bool:
    """Whether the *value* of a name is code or words, though its name or its look says
    secret. Code has no quotes around it, but neither has a password in an ``.env``, YAML or INI
    file: a value without quotes is code only if it can be nothing else. *named* tells that its
    name has a word for a secret, or for a key, in it."""
    name, bare = given.name, not given.quoted
    if bare and (given.exported or given.before == f'{name}=' and name.isupper()):
        return False
    for_secret = _for_secret(name) and (
        given.whole_line or _ENDS_FOR_SECRET.search(_joined(name)) is not None
    )
    statement = bare and value.endswith(';')
    if bare and _code(value := value.rstrip(';'), given.comma):
        glued = _GLUED.search(value)
        if not named and not glued:
            return True
        password = _BRACKETED.match(value) and len(WORD.findall(value)) < 4
        return _names(value) and not (for_secret and (glued or password))
    if _grouped(value):
        return False
    # Under a name that says little a number is as good as a word. But on a plain line, as settings
    # have them, a key can be made so, if not under a name in camelCase, which is code: secretName.
    settings = given.plain and (not named or _SECRET_NAME.search(re.sub('[.-]', '_', name)))
    if not for_secret and not settings:
        value = _NUMBER.sub('a', value)
    if not (_only_words if named else _words)(value):
        return False
    if not for_secret:
        return True
    # Only the name of a variable or a type is left. `x = y;` and `x=y,` are code, whatever y is
    # called, and a name for a secret stands for one: dev_secret, AuthConfig, "MY_API_KEY". But
    # one word can be a password, four can be a passphrase, and SecretGarden can be both.
    if not re.fullmatch(r'[A-Za-z_][\w.]*', value):
        return False
    ended = statement and given.before != f'{name}=' or given.comma and '=' in given.before
    if bare and ended:
        return True
    variable = value.isupper() and '_' in value
    ends_in_one = _ENDS_IN_ONE.search(_joined(value))
    if (variable or _FOR_PASSWORD.search(name)) and not ends_in_one:
        return False
    return _for_secret(value) and (variable or bare and 1 < len(WORD.findall(value)) < 4)


def _credential(given: NamedValue) -> bool:
    name, words = given.name, _joined(given.name)
    if given.in_a_sentence and not (_ENDS_FOR_SECRET.search(words) and random_key(given.value)):
        return False
    if _DATA_KEY.search(words) and _ID.search(given.value) and not given.plain:
        return False
    value = re.sub('^!!(?=[A-Za-z])', '', given.value)  # `!!apiKey` asks whether there is one
    if _DECIMAL.fullmatch(value):
        words = _GOES_ON.sub('', words)
    named = _SECRET_NAME.search(words) is not None and not _ERROR.search(name)
    # The look alone is enough on a whole line only: in JSON on one line, such as the event of a
    # CLI, ids look random too, and they tell which result belongs to which call.
    by_look = given.whole_line and _high_entropy(value)
    own, same = (re.sub('[.-]', '_', text.lower()).strip('_') for text in (name, value))
    if not (named or by_look) or _REFERENCE.match(value) or own.endswith(same):  # x = x, my_x = x
        return False
    if _DOTTED.match(value) and (not named or _dotted_name(value)):  # x = config.x
        return False
    return not _ordinary(given, value, named)


def _hidden(given: NamedValue) -> Iterator[Found]:
    """What to hide for a credential: its value wherever it shows. But a word, such as `petclinic`
    after `-e DB_PASSWORD=`, is part of much else in a run. It is hidden only beside its name, as it
    stands and as a key and its value stand in JSON, but for a line that is nothing else."""
    if given.plain or _grouped(given.value) or not _only_words(given.value):
        yield given.value
    else:
        between = re.sub(r'\W+', '', given.before.removeprefix(given.name))
        yield Beside(given.before, given.value)
        yield Beside(given.name + between, given.value)


def secret_values(texts: Iterable[str], *, joined: bool = False) -> set[Found]:
    """Return credential-looking values found in *texts* (JSON escapes are decoded first), which are
    *joined* from pieces or not (see :func:`~deepgym.named_values.named_values`).

    In a text that holds :data:`MARK` where a value was hidden, the value of a whole line that
    holds one is the rest of a value glued to the hidden one: it is taken whatever its name or
    entropy. A value of marks alone shows nothing and is not taken."""
    found: set[Found] = set()
    for text in texts:
        text = _ESCAPE.sub(lambda m: decoded(m[1]) if m[1] else _ESCAPED.get(m[2], m[2]), text)
        # Read as it stands and without its colours: a code ends in a letter, so a token after it
        # looks like a part of a word. Without the code one before it can go on into the next word.
        for shown in {text, COLOUR.sub('', text)}:
            found |= {match.group() for match in _TOKEN.finditer(shown)}
            found |= aws_secrets(shown)
            found |= {match.group() for match in _PRIVATE_KEY.finditer(shown) if match['end']}
            # NUL ends a variable in the environment of a process, and an address with it.
            lines = lines_with(_CARRIERS, shown.replace('\0', '\n'), after=3)
            carried = _CARRIED.finditer(lines)
            found |= {value for match in carried for value in match.groups() if value}
        for given in named_values(text, _WORDS, joined=joined):
            if len(given.value) < MIN_STREAM:
                continue
            if MARK in given.value and given.whole_line:
                found.add(given.value)
            elif _credential(given):
                found.update(_hidden(given))
    return {
        value
        for value in found
        if isinstance(value, Beside) or len(value) >= MIN_STREAM and value.replace(MARK, '')
    }


def found_in(
    texts: Sequence[str],
    groups: Iterable[Sequence[int]] = (),
    *,
    marked: bool = False,
    read: set[tuple[str, bool]] | None = None,
) -> set[Found]:
    """Return the credential-looking values in *texts*, and in each group of their indices
    joined, where a token split over them is whole; with *marked*, only where :data:`MARK` is.
    With *read*, only in those that are not in it yet, and these are added to it, each with
    whether it was joined: one that was read so is read again where it stands alone."""
    alone = set(texts)
    pieces = {''.join(texts[index] for index in group) for group in groups} - alone
    found: set[Found] = set()
    for joined, some in ((False, alone), (True, pieces)):
        new = {text for text in some if not marked or MARK in text}
        if read is not None:
            new = {text for text in new if not read & {(text, False), (text, joined)}}
            read |= {(text, joined) for text in new}
        found |= secret_values(new, joined=joined)
    return found
