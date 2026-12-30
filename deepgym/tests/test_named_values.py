"""In which forms a name and its value are read. Whether the value is a credential is not asked
here."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.named_values import named_values
from deepgym.secret_finding import secret_values
from tests.made_up_credentials import FORMS, NAMELESS_FORMS, UNQUOTED_FORMS

ALL_FORMS = {**FORMS, **UNQUOTED_FORMS, **NAMELESS_FORMS}
ANY_WORD = re.compile('.')


def _pairs(text: str) -> set[tuple[str, str]]:
    return {(given.name, given.value) for given in named_values(text, ANY_WORD)}


@pytest.mark.parametrize('form', ALL_FORMS)
def test_a_name_and_its_value_are_read_in_each_form(form: str) -> None:
    text = ALL_FORMS[form].format(n='DOOR_CODE', v='maple-77')
    text = text.replace('\\"', '"')  # as the finding of credentials reads a string of JSON
    # A cookie is read as a key, whatever its name.
    name = 'password' if form in NAMELESS_FORMS else 'DOOR_CODE'
    assert _pairs(text) & {(name, 'maple-77'), (f'{name}_cookie_key', 'maple-77')}


@pytest.mark.parametrize(
    'text,before,what',
    [
        ('code = maple', 'code = ', 'whole_line plain'),
        ('  "code": "maple",', 'code": "', 'quoted comma whole_line plain'),
        ('     7\tcode: maple', 'code: ', 'whole_line plain'),
        ('export code=maple', 'code=', 'exported whole_line plain'),
        ('  - code=maple', 'code=', 'whole_line'),
        ('+code=maple', 'code=', 'whole_line'),
        ('# code=maple', 'code=', 'whole_line'),
        ('code=maple  # the door', 'code=', 'whole_line'),
        ('doors.env:7:code=maple', 'code=', 'whole_line'),
        ('> code: maple', 'code: ', ''),
        ('ENV code maple', 'code ', 'exported'),
        ('open(door, code=maple, slow)', 'code=', 'comma'),
        ('open(door, code=maple)', 'code=', 'comma'),
        ('open(door, code="maple")', 'code="', 'quoted comma'),
        ('if code == "maple":', 'code == "', 'quoted'),
        ('knock && code=maple open door', 'code=', ''),
        ('[{"name": "code", "value": "maple"}]', 'code", "value": "', 'quoted'),
    ],
)
def test_what_stands_around_the_two_is_told(text: str, before: str, what: str) -> None:
    given = next(given for given in named_values(text, ANY_WORD) if given.name == 'code')
    told = [field for field in given._fields[3:] if getattr(given, field)]
    assert (given.value, given.before, told) == ('maple', before, what.split())


@pytest.mark.parametrize(
    'text,pair',
    [
        ('DB_PASSWORD: Xk9:mQ2vLp7', ('DB_PASSWORD', 'Xk9:mQ2vLp7')),  # no file that grep prints
        ('make CODE=[REDACTED] door', ('CODE', '[REDACTED]')),
        ('host=door,code=maple-77,open=yes', ('code', 'maple-77')),
        ('code=maple,77 door', ('code', 'maple,77')),
        ('The door refused code=maple-77.', ('code', 'maple-77')),
        ('Say code=maple-77... and wait.', ('code', 'maple-77')),
        ('Open it with --code maple-77.', ('code', 'maple-77')),
        ('open(door, code=doors[0], slow)', ('code', 'doors[0]')),
        ('sorted(doors, key=itemgetter(0)):', ('key', 'itemgetter(0)')),
        ('GET /door?code=maple-77?open=yes', ('code', 'maple-77?open=yes')),
        ('[code=maple-77]door', ('code', 'maple-77')),
        ('setenv("CODE", "-maple")', ('CODE', '-maple')),
        ('ENV CODE maple-77;', ('CODE', 'maple-77;')),
        ('CODE="maple battery 77"', ('CODE', 'maple battery 77')),
        ('{"code": "maple battery 77", "n": 1}', ('code', 'maple battery 77')),
        ("open(door, code='maple  battery')", ('code', 'maple  battery')),
        # In what is read with its blanks another name can begin.
        ('{"say": "open the door, code="maple-77""}', ('code', 'maple-77')),
        ('proxy_set_header CODE maple-77;', ('CODE', 'maple-77')),
        ('code="maple\\\\tt"', ('code', 'maple\\\\tt')),
        ('sh -c \'print("code=maple-77\\nopen=yes")\'', ('code', 'maple-77')),
        ('sh -c \'print("code: maple-77\\n")\'', ('code', 'maple-77')),
        ('Knock twice (code: maple-77)', ('code', 'maple-77')),
        ('It says code = maple,77... and more', ('code', 'maple,77')),
        ('It says code =maple-77 and more', ('code', 'maple-77')),
        ('It says code= maple-77, open=yes', ('code', 'maple-77')),
        ('It says house: B, code : maple-77, open: yes', ('code', 'maple-77')),
        ('The door key: maple-77, the code: 12', ('door key', 'maple-77')),
        ('if knock: code = maple-77; open', ('code', 'maple-77')),
        ('{house: B, code: maple-77}', ('code', 'maple-77')),
        ('door = https://example.org/?code=maple-77 and more', ('code', 'maple-77')),
        ('door=https://example.org/?code=maple-77', ('code', 'maple-77')),
        ('INFO:root:door=https://example.org/#code=maple-77', ('code', 'maple-77')),
        ('door=https://example.org/#code=maple-77', ('code', 'maple-77')),
    ],
)
def test_a_value_is_read_whole(text: str, pair: tuple[str, str]) -> None:
    assert pair in _pairs(text)


@pytest.mark.parametrize('before', ['Setup failed: ', 'INFO:root:', 'etc/app.conf:3:', '     3\t'])
@pytest.mark.parametrize(
    'line',
    [
        '"code": "maple-77"',
        "code = 'maple-77'",
        "export code='maple-77'",
        'code: maple-77',
        'code=maple-77 open door',
        '//npm.example.org/:code=maple-77',
        'requirepass maple-77',
        'masterauth maple-77',
    ],
)
def test_what_stands_before_a_line_is_not_taken_for_its_name(before: str, line: str) -> None:
    """A message, a log, grep or `cat -n` put it there."""
    name = 'password' if line.startswith(('requirepass', 'masterauth')) else 'code'
    assert (name, 'maple-77') in _pairs(before + line)


@pytest.mark.parametrize(
    'text',
    [
        'def open(door: SlidingDoor, key: DoorKey) -> None:',
        'See the code: it opens the door.',
        '    pub door_token: Token![;],',
        '    private door: Promise<Door>;',
        'sorted(doors, key=itemgetter(0, 1))',
        'if door_code == other_code:',
        '["door", "code", "maple-77"]',
        'code="maple battery\'',
        'code=" maple battery"',
        "run(['knock', '--door', '--wait'])",
        'const lock = `door-${number}`;',
        'grant the "door:open" right',
        '<Key>doors/maple-77.txt</Key>',
        'gcc -B /opt/doors -o maple main.c',
        'the weblogin needs password twice',
        '2026-12-01T23:59,maple,orchid,10,B7,1',
        'It says code = find7(door) and more.',
        'def open(code: DoorCode, slow: SlowDoor) -> None:',
        'if knock: code = other_code; open',
        'if knock and code == 77 or late:',
    ],
)
def test_this_is_no_name_with_its_value(text: str) -> None:
    assert _pairs(text) == set()


def test_only_one_in_the_middle_of_a_line_is_told_to_be_in_a_sentence() -> None:
    text = 'code = maple-77\nknock && code=maple-77 open door\nit says code = maple-77 and more'
    told = {(given.before, given.in_a_sentence) for given in named_values(text, ANY_WORD)}
    assert told == {('code = ', False), ('code=', False), ('code = ', True)}


def test_the_lines_of_a_diff_that_are_read_as_one_are_no_sentence() -> None:
    """Each is a string of its own in a recorded edit, and the next one's sign follows its value."""
    text = '     code = maple-77+    door = orchid'
    assert ('code', 'maple-77+') in _pairs(text)
    assert set(named_values(text, ANY_WORD, joined=True)) == set()


def test_what_a_browser_is_told_about_a_cookie_is_no_cookie() -> None:
    pairs = _pairs('Set-Cookie: door=maple; Path=/doors; Max-Age=31536000; Domain=example.org')
    assert {name for name, _ in pairs if name.endswith('_key')} == {'door_cookie_key'}


@pytest.mark.parametrize(
    'line',
    [
        'rows = sorted(rows, key=itemgetter(0)):',
        'client = Client(auth_token=self._environment_key, timeout=5)',
        'def sign(token: SyntaxToken, key: IDBValidKey) -> str:',
        '{"type":"object","key":"created_at","title":"Created"}',
        '+    token = next_token(stream)',
        '-const sortKey = "created_at";',
        'curl -H "Content-Type: application/json" https://example.org',
        'deploy --token-file tokens.txt --key-format fingerprint',
        '  - name: LOG_LEVEL\n    value: information',
        'monkeypatch.setenv("TOKEN_NAME", "github-actions")',
        'Cookie: theme=darkblue; layout=compact-rows',
        'ENV NODE_ENV=production  # for the image',
        '<SortKey>createdAt</SortKey>',
        'update_auth0_users = maple.update_auth0_users:main',
        'AUTH0_DOMAIN=maple-orchid.eu.example7.com',
        # The events of a CLI: a result has to find its call by the id.
        '{"type":"tool_use","id":"toolu_01D7FLrfh4GYq7yT1ULFeyMV","name":"Bash"}',
        '{"type":"thinking","signature":"EqQBCkgIBRABGAIqQL7zTfB9xW1sPq3uYv5R8k2m"}',
        'request_id=req_01AbCdEfGhIjKlMnOpQrStUv status=200',
        '< x-request-id: 7f3aB9cD-11ef-Qx99zz88',
        '{"key":"KAFKA-15000","fields":{"summary":"Slow start"}}',
        '{"primary_key":"7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a","n":1}',
        'put(cacheKey="user:7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a")',
        '- object_key: 7f3a9b1c-11ef-4a2b-9c3d-0f1e2d3c4b5a',
        '{"info_key":"s3://orchids/7f3aB9cD11efQx99zz88/info.json","n":1}',
        '<Contents><Key>logs/2024/12/25/app-7f9c4d.log.gz</Key></Contents>',
        'GET key=user:42:profile ttl=5',
        'done, tokens=104857600 cost=1',
        'jq --sort-keys data/2024.json',
        '    secretName: web-tls-01',
        "KeyError: 'revenue_2024'",
        'make -B VERSION=7f3aB9cD11efQx99zz88 door',
        'revoke(token, token_type_hint="access_token")',
        'load_key(data, password=passphrase)',
        "SIZE_PAT = r'(small|middle|large|huge)'",
        'The door identified by `orchid_lantern` is open.',
    ],
)
def test_ordinary_code_and_words_in_these_forms_are_no_credential(line: str) -> None:
    assert secret_values([line]) == set()


# For each pattern a line in which the next try can start inside what the last one read in vain.
HOSTILE = """
import re, resource
from deepgym.named_values import named_values
from tests.linear_time import assert_linear_time
resource.setrlimit(resource.RLIMIT_CPU, (300, 300))  # a text that is never read ends here
texts = lambda many: (
    'a=' + ',' * many + 'x', 'a=' + ':' * many + 'x', 'a=b' + ' ' * many + 'c # d',  # whole lines
    ' ' * many + '!',
    'a:1:' * many, 'a-1-' * many, '1\\t' * many,  # after a file and a line
    'a.' * many + '!', 'sk-.' * many + '!', '"a":' * many, '`' * many, 'a:' * many,  # in quotes
    'a="' + 'b' * many, 'a="' + 'b ' * many, 'a="b ' * many, 'a="b' + ' ' * many + "'",  # in quotes
    'a: b="' * many,  # one that is read as the type of another
    'a=' + '(' * many, 'a=' + '[' * many, '?a=b' * many + '(', ',a=b' * many + '(',  # without
    '{a=b' * many + '(', '#a=b' * many + '(', ':a=b' * many + '(',
    '--a=' * many + '(', 'a=a' * many + '(',  # as the value of another
    'x a: ' * many + '"', 'x a: b' + ',' * many + '"', 'a: ' + 'b ' * many,  # after other words
    ':a: ' * many + '"',
    ' a = ' * many, ' a' + ' ' * many + 'b', ' a =' + ' ' * many + '(',  # in a sentence
    ' a = 1' + 'b,' * many + '(', ' a : 1' * many + '(', ' a: ' + 'b' * many, ' a = 1;' * many,
    ' a ' * many, ' a key' * many, ' key ' * many, ' ' + 'a' * many + ' key',
    '"a: ' * many, '"a.' * many, '-H "' * many,  # a header
    'set(' * many, 'set' * many, 'header' * many, 'add( ' * many, '"--a", ' * many,  # arguments
    'name: x' + '\\n' * many + 'y', '"name":"a","x":"y",' * many, 'name' * many,  # apart
    'name: a\\nb: c\\n' * many,
    '--a ' * many, '-' * many, 'config set ' * many, 'config ' + '-' * many,
    'config' + ' --config' * many + '!', 'config --a set ' * many,  # a space
    'ENV a\\n' * many, 'ENV a ' * many, 'login a ' * many, 'login ' + 'a' * many,
    'requirepass ' * many,
    'password ' * many, 'identified with a ' * many, 'identified ' + ' ' * many,
    '<a>' * many, '<a.' * many,  # XML
    'cookie: ' * many, 'cookie: a' + '.' * many, '-b a=b ' * many,  # cookies
    '\\x1b[' * many, '\\x1b[' + '1' * many,
)
for short, long in zip(texts(2_500), texts(40_000)):
    assert_linear_time(lambda text: list(named_values(text, re.compile('.'))), short, long)
print('read')
"""


def test_a_hostile_text_is_read_at_once() -> None:
    command, here = [sys.executable, '-c', HOSTILE], Path(__file__).parents[1]
    run = subprocess.run(command, capture_output=True, text=True, cwd=here)
    assert run.stdout == 'read\n', run.stderr
