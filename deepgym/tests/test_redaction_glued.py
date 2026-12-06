"""A value that looks like a credential only once the one beside it is hidden: a token right
after a key (its prefix starts a word only after the mark), and an assignment's value that
holds a mark. Every redactor that detects reads the hidden texts again and hides it too, and so
does every copy made with one: a trajectory, an export and a dataset. Every key here is fake."""

from pathlib import Path

import pytest

from deepgym.dataset import DatasetSpec, build_dataset, write_dataset
from deepgym.models import Action, Observation, Trajectory
from deepgym.redaction import MARK, redact_text, redactor
from deepgym.traces import export_traces
from deepgym.traces.redacted import redact_trajectory
from tests.agents.test_cli_found_when_hidden import GITHUB, KEY  # KEY: a run's own, known
from tests.test_dataset import _trace

AWS = 'AKIA' + 'FAKEFAKEFAKEFAKE'  # found by its prefix alone; a word ends after 16 more
GLUED = {
    'token-after-a-known-key': ([KEY], f'{KEY}{GITHUB} ok', f'{MARK}{MARK} ok'),
    'token-after-a-found-key': ([], f'creds {AWS}{GITHUB}', f'creds {MARK}{MARK}'),
    'value-with-a-known-key': ([KEY], f'X=run42-{KEY}', f'X={MARK}'),
    'value-with-a-found-key': ([], f'CACHE_ID=run42-{AWS}', f'CACHE_ID={MARK}'),
}


@pytest.mark.parametrize(('known', 'text', 'clean'), GLUED.values(), ids=GLUED)
def test_a_value_glued_to_a_hidden_one_is_hidden_too(
    known: list[str], text: str, clean: str
) -> None:
    assert redact_text(text, known) == clean
    assert redactor(known, carry=True)([text]) == [clean]


def test_a_token_glued_to_a_key_over_two_texts_of_a_group_is_hidden() -> None:
    # A field's texts over two events, with another event's text between them.
    texts = [f'say {KEY}{GITHUB[:10]}', 'other', f'{GITHUB[10:]} end']

    clean = redactor([KEY])(texts, [[0, 2]])

    assert clean == [f'say {MARK}{MARK}', 'other', f'{MARK} end']


def test_a_carrying_redactor_hides_a_glued_value_in_later_calls() -> None:
    carrying, forgetting = redactor([KEY], carry=True), redactor([KEY])
    for scrub in (carrying, forgetting):
        assert scrub([f'X=run42-{KEY}']) == [f'X={MARK}']

    assert carrying([f'echo run42-{KEY} done']) == [f'echo {MARK} done']
    assert forgetting([f'echo run42-{KEY} done']) == [f'echo run42-{MARK} done']
    # A later call still reads its own hidden texts, once something is carried.
    assert carrying([f'{KEY}{GITHUB}']) == [f'{MARK}{MARK}']


def test_a_set_of_secrets_is_read_at_each_call() -> None:
    secrets = {'first-fixture-key'}
    scrub = redactor(secrets, carry=True)
    assert scrub(['second-fixture-key']) == ['second-fixture-key']

    secrets.add('second-fixture-key')

    assert scrub(['second-fixture-key and first-fixture-key']) == [f'{MARK} and {MARK}']


def test_a_trajectory_redacted_once_hides_a_token_glued_to_a_found_key() -> None:
    shown = Observation(content=f'config leaked {AWS}{GITHUB}', step=0)
    trajectory = Trajectory(steps=[(shown, Action(action_type='code', content='ls'))])

    ((observation, _),) = redact_trajectory(trajectory)[0].steps

    assert observation.content == f'config leaked {MARK}{MARK}'


def test_known_values_alone_are_hidden_as_written() -> None:
    # What a verifier reads: only the run's own key is hidden, never what detection finds.
    assert redactor([KEY], detect=False)([f'{KEY}{GITHUB}']) == [f'{MARK}{GITHUB}']


def test_an_export_hides_a_token_glued_to_a_found_key(tmp_path: Path) -> None:
    trace = _trace('t1', f'with {AWS}{GITHUB}')

    export_traces([trace], 'jsonl', tmp_path / 'out.jsonl')

    exported = (tmp_path / 'out.jsonl').read_text()
    assert GITHUB[4:] not in exported and f'with {MARK}{MARK}' in exported


def test_a_dataset_hides_a_value_glued_to_a_found_key(tmp_path: Path) -> None:
    trace = _trace('t1', f'with {AWS}{GITHUB}\nCACHE_ID=run42-{AWS}')
    dataset = build_dataset([trace], DatasetSpec(test_ratio=0, val_ratio=0))

    write_dataset(dataset, tmp_path / 'ds', name='notes', version='1.0.0', formats=['atif'])

    files = [path.read_bytes() for path in (tmp_path / 'ds').rglob('*') if path.is_file()]
    assert len(files) > 2 and not any(b'ghp_' in data or b'run42' in data for data in files)
    assert f'CACHE_ID={MARK}' in (tmp_path / 'ds' / 'train.jsonl').read_text()
