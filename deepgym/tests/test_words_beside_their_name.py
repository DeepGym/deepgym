"""A credential that is found beside its name is hidden wherever it shows. But a password of words
alone, `-e DB_PASSWORD=petclinic`, is part of much else in a run: it is hidden only beside its name,
if it did not stand on a line of its own. Every value here is made up."""

import base64
import json
from urllib.parse import quote

import pytest

from deepgym.json_redaction import redact_json, redact_run
from deepgym.redaction import redact_text, redactor

STRONG = 'q7kz3mvn/2xw8trp4'
FORMS = [
    'docker run -e DB_PASSWORD={} -d mysql',
    "client = connect(host, password='{}')",
    'mysql --password {} shop',
    '{{"host": "db", "password": "{}"}}',
    '  environment:\n    - DB_PASSWORD={}',
    '+DB_PASSWORD={}',
    "GRANT ALL TO app IDENTIFIED BY '{}';",
    '- **Password:** {}',
]


@pytest.mark.parametrize('form', FORMS)
def test_words_are_hidden_beside_their_name_only(form: str) -> None:
    said = redact_text(f'{form.format("petclinic")}\nsee samples/petclinic/pom.xml', ())
    assert said == f'{form.format("[REDACTED]")}\nsee samples/petclinic/pom.xml'


def test_a_type_after_other_words_is_hidden_beside_its_name_only() -> None:
    said = redact_text('    private token: Promise<Door>\nopen(): Promise<Door>', ())
    assert said == '    private token: [REDACTED]\nopen(): Promise<Door>'


@pytest.mark.parametrize('form', FORMS)
def test_a_strong_value_is_hidden_everywhere_in_every_spelling_and_later(form: str) -> None:
    redact = redactor((), carry=True)
    redact([form.format(STRONG)])
    spellings = [STRONG, quote(STRONG, safe=''), STRONG.encode().hex(), json.dumps({'a': STRONG})]
    spellings.append(base64.b64encode(f'app:{STRONG}'.encode()).decode())
    for later in redact([f'see {spelled} here' for spelled in spellings]):
        assert '[REDACTED]' in later and STRONG[:8] not in later


@pytest.mark.parametrize(
    'value',
    # One digit, a sign, five consonants in a row, letters in groups, 16 letters, or 12 words.
    'petclinic1 Sunshine2024 pet!clinic orchidkvbtz pybh-nlsc-gsly zowekurmabytelin'.split()
    + ['maple-cedar-orchid-falcon-garden-sea-sun-day-oak-ivy-fig-ash'],
)
def test_all_but_words_is_strong(value: str) -> None:
    assert value not in redact_text(f'run -e DB_PASSWORD={value} now\nand {value} here', ())


@pytest.mark.parametrize(
    'line', ['DB_PASSWORD=petclinic', '  password: "petclinic",', '7\tdb_pw: petclinic']
)
def test_on_a_line_of_their_own_words_are_hidden_everywhere(line: str) -> None:
    assert 'petclinic' not in redact_text(f'{line}\nsee samples/petclinic/pom.xml', ())


def test_a_key_and_its_value_in_json_are_such_a_pair_too() -> None:
    run = [
        {'env': {'DB_PASSWORD': 'petclinic', 'DB_NAME': 'petclinic'}},
        {'env': [{'name': 'DB_PASSWORD', 'value': 'petclinic'}], 'path': 'samples/petclinic'},
    ]
    hidden = [
        {'env': {'DB_PASSWORD': '[REDACTED]', 'DB_NAME': 'petclinic'}},
        {'env': [{'name': 'DB_PASSWORD', 'value': '[REDACTED]'}], 'path': 'samples/petclinic'},
    ]
    events = json.loads(json.dumps(run))
    printed, found = redact_run(events, run, (), (), '\n'.join(map(json.dumps, run)))
    assert events == hidden and [*map(json.loads, printed.split('\n'))] == hidden
    # Another copy of the run, hidden with what was found in it.
    assert redact_json(run, redactor(found, detect=False)) == hidden
