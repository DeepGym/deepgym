"""Find the values in a text that look like credentials.

They are known token prefixes, URL passwords, Bearer and Authorization header tokens, private
keys, and ``.env`` or config-file assignments whose name says secret or whose value is
high-entropy, unless the value is ordinary code or words (:func:`_ordinary`). Each value found is
hidden wherever a run holds it, so a word taken for a credential makes the run hard to read. A
credential that stays readable is worse: where a value can be either, it is one.
"""

from __future__ import annotations

import codecs
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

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
    r'|[rs]k_live_[A-Za-z0-9]{20,}|eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,})'
    r'|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----',
    re.S,
)
# A URL password but the usual placeholders, or a token after Bearer or an Authorization header's
# scheme, but not the next word of a sentence about a bearer.
_CARRIED = re.compile(
    r'(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]+:(?!(?:password|postgres)@)([^\s/@]+)@'
    r'|(?i:\bbearer|authorization["\']?\s*[:=]\s*["\']?\w+)'
    r'\s+(?!(?i:authentication|authorization|credentials?|exchanges?|requests?)\.?(?![\w.~+/=-]))'
    r'([\w.~+/-]+=*)'
)
# A whole `NAME=value` or `"name": "value"` line, after an optional `cat -n` or Read number.
_ASSIGNMENT = re.compile(
    r'^[ \t]*(?:\d+[\t:\u2192][ \t]*)?(?P<export>export[ \t]+)?["\']?(?P<name>[A-Za-z_][\w.-]*)'
    r'["\']?(?P<sign>[ \t]*[:=][ \t]*)(?P<quote>["\']?)(?P<value>[^\s"\'`]+?)["\']?'
    r'(?P<comma>[ \t]*,)?[ \t]*$',
    re.M,
)
# Where a word starts in a name: db_pw, dbPw, but not in enclave.
_START = r'(?-i:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))'
# The words for a password, in other languages too, and with `_` for the letter that is not in a-z
# (see _WORD). The last ones stand inside other words as well.
_PASSWORD = (
    r'pass(?:w(?:or)?d|phrase|code)?|pwd|passwort|kennwort|contrase[nñ_]a|mot[_.-]?de[_.-]?passe'
    r'|wachtwoord|passord|l[oö_]senord|adgangskode|salasana'
    rf'|{_START}(?:clave|has[lł_]o|heslo|parola|senha)'
)
_SECRET = rf'{_PASSWORD}|secrets?|token|credentials?|auth'
# A name ending in, or with a part that is, KEY, TOKEN, SECRET, PASS, PASSWD, PWD and so on, or
# with PW as a whole part.
_SECRET_NAME = re.compile(rf'(?i)(?:keys?|tokens|{_SECRET}|{_START}pw)(?:$|[_.-])')
# A decimal number under a name that goes on after PASS or KEY, such as `pass_rate`, is a measure.
_GOES_ON = re.compile(r'(?i)(?:pass|keys?)[_.-](?=.)')
_DECIMAL = re.compile(r'-?\d+\.\d+(?:[eE][+-]?\d+)?')
# What stands for a value, or is said about it in a schema or a message.
_REFERENCE = re.compile(
    r'[$<{%]|(?:[A-Za-z_]\w*(?:\.\w+)+|process\.env\.\w+!'
    r'|(?i:disabled|incorrect|optional|required|undefined))$'
)
# The words of a name, as code and settings put them together: created_at, HTTPBearer, dot-atom.
_WORD = re.compile(r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+')
# A name of small letters, of capitals or in camelCase, after up to four capitals (OAuth) and with
# a short number at most (Uint8Array), or a short number and its unit (7B). Letters and digits at
# random are none. Nor are 16 letters of one case: few words are so long, and an app password that
# Google gives out is.
_NAME = re.compile(
    r'(?:[A-Z]{1,15}|[A-Z]{0,4}[a-z]{1,15}(?:\d{0,3}[A-Z][a-z]{2,14})*)\d{0,3}$|\d{1,3}[A-Za-z]?$'
)
# Under a name with a word for a secret a digit is in no word, and neither are five consonants in a
# row, but for https and passphrase: a third of random keys of 12 letters have no such five.
_NO_WORD = re.compile(r'(?i)[0-9]|(?!https:|ssphr)[b-df-hj-np-tv-xz]{5}')
# A name, its words joined with `_`, under which plain words can be a credential too: one with a
# word for a secret in it, unless it is about one, as `token_type` is. Under any other, such as
# `cache_key` or `max_tokens`, words are only words. `value` is where a Kubernetes file puts the
# password that the line before names.
_FOR_SECRET = re.compile(
    rf'(?i)(?:{_SECRET}|(?<=_)pw|(?-i:^PW)'
    r'|^value|(?:access|admin|api|app|auth|backup|client|crypto?|(?:de|en)crypt(?:ion)?|deploy'
    r'|hmac|jwt|licen[cs]e|master|mfa|otp|pairing|pass|private|psk|recovery|salt|secret'
    r'|secur(?:e|ity)|session|shared|signing|ssh|totp|unseal|vault|webhook|wifi|wpa)_?keys?)(?:_|$)'
)
_ABOUT = re.compile(r'(?i)_(?:endpoint|file|header|id|method|name|path|type|ur[il])s?$')
_FOR_PASSWORD = re.compile(rf'(?i){_PASSWORD}|pw')
# SecretStr and SecretBytes are the types of pydantic for one.
_ENDS_IN_ONE = re.compile(rf'(?i)(?:^|_)(?:{_SECRET}|tokens|keys?|pw|secret_(?:str|bytes))$')
# A call, an index or a tuple, whole or cut off at the end of its line.
_CALL = re.compile(r'(?:[A-Za-z_][\w.]*(?:->\w+)*)?[(\[][\w.,:;=+*/|&<>@%~()\[\]{}-]*$')
_CLOSES = {')': '(', ']': '[', '}': '{'}
# In a password with brackets something may follow the last one: ab(c)d2024. In code only the name
# of a type does: []byte(text).
_GLUED = re.compile(r'[)\]}]\w')
# One word with one or a number in brackets, maple(battery) or maple[1]: a password can look so.
_BRACKETED = re.compile(r'[A-Za-z0-9]+(?:\([A-Za-z0-9]+\)|\[\d+\])$')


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


def _for_secret(name: str) -> bool:
    name = '_'.join(_WORD.findall(name))
    return _FOR_SECRET.search(name) is not None and not _ABOUT.search(name)


def _names(value: str) -> bool:
    return all(map(_NAME.match, re.findall('[A-Za-z0-9]+', value)))


def _words(value: str) -> bool:
    """Whether *value* is names that signs join, and neither letters in groups, as keys are written
    (the first or the last can differ, as a prefix or a check letter)."""
    sizes = [len(group) for group in re.split('[_./:-]+', value.strip('_./:-'))]
    runs = (sizes, sizes[1:], sizes[:-1])
    if any(len(run) > 2 and len({*run}) == 1 for run in runs):
        return False
    return re.fullmatch(r'[\w./:-]+', value) is not None and _names(value)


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


def _ordinary(line: re.Match[str]) -> bool:
    """Whether the value of an assignment is code or words, though its name or its look says
    secret. Code has no quotes around it, but neither has a password in an ``.env``, YAML or INI
    file: a value without quotes is code only if it can be nothing else."""
    name, value, bare = line['name'], line['value'], not line['quote']
    if bare and (line['export'] or line['sign'] == '=' and name.isupper()):
        return False
    named, for_secret = _SECRET_NAME.search(name), _for_secret(name)
    statement = bare and value.endswith(';')
    if bare and _code(value := value.rstrip(';'), bool(line['comma'])):
        glued = _GLUED.search(value)
        if not named and not glued:
            return True
        return _names(value) and not (for_secret and (glued or _BRACKETED.match(value)))
    if named and (_NO_WORD.search(value) or len(_WORD.findall(value)) > 11):
        return False  # 12 words are a recovery phrase
    if not _words(value):
        return False
    if not for_secret:
        return True
    # Only the name of a variable or a type is left. `x = y;` and `x=y,` are code, whatever y is
    # called, and a name for a secret stands for one: dev_secret, AuthConfig, "MY_API_KEY". But
    # one word can be a password, four can be a passphrase, and SecretGarden can be both.
    if not re.fullmatch(r'[A-Za-z_][\w.]*', value):
        return False
    ended = statement and line['sign'] != '=' or line['comma'] and '=' in line['sign']
    if bare and ended:
        return True
    variable = value.isupper() and '_' in value
    ends_in_one = _ENDS_IN_ONE.search('_'.join(_WORD.findall(value)))
    if (variable or _FOR_PASSWORD.search(name)) and not ends_in_one:
        return False
    return _for_secret(value) and (variable or bare and 1 < len(_WORD.findall(value)) < 4)


def secret_values(texts: Iterable[str]) -> set[str]:
    """Return credential-looking values found in *texts* (JSON escapes are decoded first).

    In a text that holds :data:`MARK` where a value was hidden, an assignment's value that
    holds one is the rest of a value glued to the hidden one: it is taken whatever its name or
    entropy. A value of marks alone shows nothing and is not taken."""
    found = set()
    for text in texts:
        text = _ESCAPE.sub(lambda m: decoded(m[1]) if m[1] else _ESCAPED.get(m[2], m[2]), text)
        found |= {match.group() for match in _TOKEN.finditer(text)}
        found |= {value for match in _CARRIED.finditer(text) for value in match.groups() if value}
        # A line can end in `\r\n` (Windows, a terminal) or in `\r` alone (a progress bar) too. The
        # patterns above read the text as it is: a private key's base64 holds its own line ends.
        for line in _ASSIGNMENT.finditer(text.replace('\r', '\n')):
            name, value = line['name'], line['value']
            named = _GOES_ON.sub('', name) if _DECIMAL.fullmatch(value) else name
            own, same = (re.sub('[.-]', '_', text.lower()).strip('_') for text in (name, value))
            if MARK in value:
                found.add(value)
            elif _REFERENCE.match(value) or own.endswith(same):  # x = x, PGPASSWORD=password
                continue
            elif (_SECRET_NAME.search(named) or _high_entropy(value)) and not _ordinary(line):
                found.add(value)
    return {value for value in found if len(value) >= MIN_STREAM and value.replace(MARK, '')}


def found_in(
    texts: Sequence[str], groups: Iterable[Sequence[int]] = (), *, marked: bool = False
) -> set[str]:
    """Return the credential-looking values in *texts*, and in each group of their indices
    joined, where a token split over them is whole; with *marked*, only where :data:`MARK` is."""
    joined = (''.join(texts[index] for index in group) for group in groups)
    return secret_values(text for text in (*texts, *joined) if not marked or MARK in text)
