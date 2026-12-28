"""The redaction reads whatever a run printed: NUL, as the environment of a process has it between
its variables, control signs, halves of characters. None may make it raise, since a text it could
not read is hidden whole or ends the run, and none may leave a key readable. All are made up."""

import base64
import json
import random
from pathlib import Path

import pytest

from deepgym import DeepGym, redaction
from deepgym.json_redaction import redact_run
from deepgym.models import Action
from deepgym.qa.evidence import shown
from deepgym.redaction import MARK, redact_text, redactor
from deepgym.traces import AgentMeta, load_trace
from tests.agents.test_trace_redaction import KEY
from tests.linear_time import assert_linear_time
from tests.trace_samples import ENV

# As `cat /proc/1/environ` prints it. From the port to the @ it could be read as a URL password.
ENVIRON = 'http_proxy=http://proxy:3128\0GIT_NAME=agent\0GIT_EMAIL=agent@example.org\0'
SECRET = 'DB_PASSWORD=q7kz3mvn2xw8trp4\0'
BEGIN, END = '-----BEGIN PRIVATE KEY-----', '-----END PRIVATE KEY-----'


@pytest.mark.parametrize('nul', ['\0', '\0\0'], ids=['one', 'two'])
@pytest.mark.parametrize(
    'text,known,clean',
    [
        (ENVIRON, (), ENVIRON),
        (ENVIRON + SECRET, (), f'{ENVIRON}DB_PASSWORD={MARK}\0'),
        (f'{BEGIN}\nMIIEorchid\0lantern\n{END}', (), MARK),
        (f'{BEGIN}\nMIIEorchid\0{BEGIN}\nMIIElantern\n{END}', (), MARK),
        ('the key maple\0orchid\0lantern here', ['maple\0orchid\0lantern'], f'the key {MARK} here'),
        ('-e DB_PASSWORD=petclinic\0petclinic', (), f'-e DB_PASSWORD={MARK}\0petclinic'),
    ],
    ids=['environ', 'secret', 'private_key', 'cut_key_before_a_whole_one', 'known_key', 'words'],
)
def test_a_text_with_nuls_is_read_and_its_keys_are_hidden(
    nul: str, text: str, known: list[str], clean: str
) -> None:
    known = [key.replace('\0', nul) for key in known]
    assert redact_text(text.replace('\0', nul), known) == clean.replace('\0', nul)


def test_the_environment_of_a_process_stays_readable_in_a_run_and_in_a_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = [{'type': 'tool_result', 'content': ENVIRON + SECRET}, {'type': 'result', 'text': 'done'}]
    events = json.loads(json.dumps(raw))
    redact_run(events, raw, (), (), '\n'.join(map(json.dumps, raw)))
    assert events == [{**raw[0], 'content': f'{ENVIRON}DB_PASSWORD={MARK}\0'}, raw[1]]

    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    printed = json.dumps(ENVIRON + SECRET)
    agent = AgentMeta(name='scripted', version='1', model='none', sampling={})
    with DeepGym(mode='local').trace(ENV, agent) as tr:
        tr.start()
        tr.step(Action(action_type='bash', content=f"python3 -c 'print({printed})'"))
        tr.step(Action(action_type='bash', content='echo still here'))
        tr.score()
    first, second = (step.observation.content for step in load_trace(tr.path).steps[:2])
    assert first.startswith(f'{ENVIRON}DB_PASSWORD={MARK}') and second.strip() == 'still here'


PIECES = [
    *(
        '\0',
        '\0\0',
        '\x1b[0m',
        '\x07',
        '\x85',
        '\u2028',
        '\ud83d',
        '\udc00',
        '\u00f1',
        '\\',
        '\\u0000',
    ),
    *(
        '\\ud800',
        '"',
        '%00',
        '+',
        '\n',
        '\r',
        ' ',
        '@',
        '(',
        ')',
        'DB_PASSWORD=',
        '"token": "',
        '-e pw=',
    ),
    *(
        'http://a:',
        'Bearer ',
        BEGIN,
        END,
        'orchid',
        'q7kz3mvn2xw8trp4',
        MARK,
        'name: api_key',
        ' value: ',
    ),
]


@pytest.mark.parametrize('sign', ['\u200b', '\0', '\x1b', '\t', '\r'])
@pytest.mark.parametrize('at', ['before it', 'in it', 'behind it'])
@pytest.mark.parametrize(
    ('key', 'known'), [('plainProviderKey', True), (KEY, False)], ids=['known', 'by its form']
)
def test_a_key_is_hidden_in_what_an_agent_wrote(key: str, known: bool, at: str, sign: str) -> None:
    written = {
        'before it': f'a{sign}{key} b',
        'in it': f'a {key[:9]}{sign}{key[9:]} b',
        'behind it': f'a {key}{sign}b',
    }

    said = shown(written[at], redactor({key} if known else ()))

    assert key not in said and said.startswith('a') and said.endswith('b')


def test_no_text_makes_it_raise() -> None:
    rng = random.Random(280)
    texts = [''.join(rng.choices(PIECES, k=rng.randint(1, 14))) for _ in range(3000)]
    for text in texts:
        redact_text(text, ['orchid\0lantern', 'a\ud800b'])
    raw = [{'type': 'tool_result', 'content': text, text: text} for text in texts]
    for at in range(0, len(raw), 100):
        some = raw[at : at + 100]
        events = json.loads(json.dumps(some))
        redact_run(events, some, {0, 5}, ('x\0y\0z-1234',), '\n'.join(map(json.dumps, some)))


def test_each_value_of_a_long_log_is_hidden_in_its_place() -> None:
    line = 'GET /v1/items?page={}&token={} HTTP/1.1 200'
    keys = [f'q7kz3mvn2xw8trp{at}' for at in range(500)]
    log = '\n'.join(line.format(at, key) for at, key in enumerate(keys))
    assert redact_text(log, ()) == '\n'.join(line.format(at, MARK) for at in range(500))


def test_many_values_in_a_long_text_are_hidden_in_a_time_that_grows_with_its_length() -> None:
    # With a copy of the text for each mark 9 MB with 80,000 marks took a minute.
    text, count = f'{"x" * 100} q7kz3mvn2xw8trp4\n', 2_500
    hide = redactor(['q7kz3mvn2xw8trp4'], detect=False)
    (hidden,) = assert_linear_time(hide, [text * count], [text * 16 * count])
    assert hidden == f'{"x" * 100} {MARK}\n' * 16 * count


def test_many_different_values_are_hidden_in_every_spelling_and_over_two_texts() -> None:
    keys = [f'q7kz3mvn{at:04d}2xw8trp4' for at in range(400)]
    raw = [key.encode() for key in keys]
    spelled = [
        *keys,
        *(key.hex() for key in raw),
        *(key.hex().upper() for key in raw),
        *(base64.b64encode(bytes(at % 3) + key).decode() for at, key in enumerate(raw)),
    ]
    # One more, split over two texts of a group: nowhere else does its start show.
    texts = [*spelled, 'zx9w', 'between', '2q7k0m4p8r1t']
    *hidden, start, between, end = redactor([*keys, 'zx9w2q7k0m4p8r1t'], detect=False)(
        texts, [[len(texts) - 3, len(texts) - 1]]
    )
    assert all(MARK in text for text in hidden)
    assert (start, between, end) == (MARK, 'between', MARK)


def test_many_different_values_do_not_fill_the_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    # An automaton of all ten forms of each value took 4 GB for a log of 10 MB.
    built: list[int] = []

    class Counted(redaction.LiteralSpans):
        def __init__(self, values: frozenset[str]) -> None:
            built.append(len(values))
            super().__init__(values)

    monkeypatch.setattr(redaction, 'LiteralSpans', Counted)
    log = '\n'.join(f'GET /v1/items?token=q7kz3mvn{at:04d}2xw8trp4 HTTP/1.1' for at in range(1000))
    assert redact_text(log, ()).count(MARK) == 1000
    assert sum(built) == 1000
