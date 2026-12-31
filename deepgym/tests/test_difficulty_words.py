"""A gym's difficulty is a word that somebody wrote, or that nobody did. DeepGym makes none up, and
says what measures it."""

import asyncio
import json
import sys
from functools import partial
from pathlib import Path
from typing import get_args

import httpx
import pytest

from deepgym import AsyncDeepGym, registry
from deepgym.api.schemas import APIEnvironment
from deepgym.cli import main
from deepgym.console.environments import _row, summarize
from deepgym.factory.check import static_checks
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.harbor import HarborEnvironment, export_environment, register_tasks
from deepgym.integrations.hf import environment_from_dict, environment_to_dict
from deepgym.models import Environment, MultiTurnEnvironment, RunResult, stated_difficulty
from deepgym.registry import load_environment, load_environment_dir
from deepgym.screen_table import difficulty_line
from deepgym.session_env import as_session_env
from deepgym.traces.schema import environment_sha256
from tests.test_harbor import HELLO
from tests.test_harbor_task_config import task_folder

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def _gym(parent: Path, word: str | None, kind: Kind = 'function', name: str = 'gym') -> Path:
    """A new gym whose metadata.json gives *word* for its difficulty, or none."""
    gym = scaffold(name, kind, parent)
    path = gym / 'metadata.json'
    metadata = json.loads(path.read_text()) | {'difficulty': word}
    path.write_text(json.dumps({k: v for k, v in metadata.items() if v is not None}))
    return gym


def _said(gym: Path) -> str:
    """What `deepgym check` says of its metadata."""
    (check,) = [check for check in static_checks(gym) if check.name == 'metadata']
    assert check.status == 'pass'
    return check.details


@pytest.mark.parametrize('kind', get_args(Kind))
def test_a_new_gym_is_unmeasured(tmp_path: Path, kind: Kind) -> None:
    gym = scaffold('fresh', kind, tmp_path)
    assert json.loads((gym / 'metadata.json').read_text())['difficulty'] == 'unmeasured'
    assert load_environment_dir(gym).difficulty == 'unmeasured'


@pytest.mark.parametrize(
    ('word', 'said'),
    [
        ('easy', 'easy (a guess unless deepgym screen measured it)'),
        ('unmeasured', 'unmeasured (deepgym screen measures it)'),
        (None, 'unmeasured (deepgym screen measures it)'),
    ],
)
def test_check_says_what_the_word_is_worth(tmp_path: Path, word: str | None, said: str) -> None:
    assert _said(_gym(tmp_path, word)) == f"coding env 'gym', difficulty {said}"


@pytest.mark.parametrize('kind', ['function', 'multi-turn'])
def test_a_gym_that_says_nothing_keeps_its_hash(tmp_path: Path, kind: Kind) -> None:
    """The hash of each such gym in a trace or a screen was made with the default until 0.8.23,
    `medium`. Now it is said to be unmeasured, and that changes no hash."""
    gyms = [_gym(tmp_path / str(word), word, kind) for word in (None, 'medium')]
    silent, medium = map(load_environment_dir, gyms)
    assert silent.difficulty == 'unmeasured' and not stated_difficulty(silent)
    assert stated_difficulty(medium) == {'difficulty': 'medium'}
    assert environment_sha256(silent) == environment_sha256(medium)


_MADE = {'task': 'Print 1.', 'verifier_code': 'return 1.0'}
_WITH_A_FUNCTION = {**_MADE, 'verifier_code': 'def verify(path):\n    return 1.0\n'}


@pytest.mark.parametrize(
    ('env', 'by_0_8_23'),
    [
        (Environment(**_MADE), 'b2d14db19a52b63f'),
        (Environment(**_MADE, difficulty='medium'), 'b2d14db19a52b63f'),
        (Environment(**_MADE, difficulty='unmeasured'), 'f3614c3834d3f4c9'),
        (Environment(**_MADE, difficulty='hard'), '81cae4383cfed6d3'),
        (as_session_env(Environment(**_MADE)), 'ebfb62a2ed5e4228'),
        (APIEnvironment(**_MADE).to_environment(), 'b2d14db19a52b63f'),
        (environment_from_dict(environment_to_dict(Environment(**_MADE))), 'b2d14db19a52b63f'),
        (HarborEnvironment.from_dir(HELLO), '18679d5b529dcf5e'),
        (as_session_env(Environment(**_WITH_A_FUNCTION)), '1e3768be4707be40'),
    ],
)
def test_each_hash_is_the_one_that_0_8_23_made(env: Environment, by_0_8_23: str) -> None:
    """Else nothing that ran before could be compared with what runs now."""
    assert environment_sha256(env).startswith(by_0_8_23)


@pytest.mark.parametrize('word', [None, 'medium', 'hard'])
def test_only_a_word_that_somebody_gave_is_passed_on(
    word: str | None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whoever gets it could not tell a default from the maker's word."""
    sent: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)['environment'])
        result = RunResult(score=1.0, passed=True, output='', stderr='', exit_code=0,
                           execution_time_ms=1.0, sandbox_id='there')  # fmt: skip
        return httpx.Response(200, json=result.model_dump(mode='json'))

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(answer))
    monkeypatch.setattr('httpx.AsyncClient', client)
    env = Environment(**_MADE, **({'difficulty': word} if word else {}))
    asyncio.run(AsyncDeepGym(api_url='http://there').run(env, 'x'))

    given = ['--difficulty', word] if word else []
    argv = ['deepgym', 'create', '--name', 'n', '--task', 't', '--verifier', 'return 1.0', *given]
    monkeypatch.setattr(sys, 'argv', argv)
    main()
    sent.append(json.loads(capsys.readouterr().out))

    assert [each.get('difficulty') for each in sent] == [word, word]


@pytest.mark.parametrize(
    ('metadata', 'word'),
    [
        ('[metadata]\ndifficulty = "hard"', 'hard'),
        ('[metadata]\ndifficulty = "extreme"', None),
        ('[metadata]\ndifficulty = ["hard"]', None),
        ('metadata = "hard"', None),
        ('', None),
    ],
)
def test_a_task_of_harbors_has_the_word_of_its_maker(
    tmp_path: Path, registry_cache: Path, metadata: str, word: str | None
) -> None:
    folder = task_folder(tmp_path / 'one', f'{metadata}\n[environment]\ndocker_image = "x"\n')
    env = load_environment_dir(folder)
    assert env.difficulty == (word or 'unmeasured') and bool(stated_difficulty(env)) == bool(word)

    register_tasks('theirs', [folder])
    (entry,) = [e for e in registry.list_environments() if e.get('benchmark') == 'theirs']
    assert summarize(entry, []).difficulty == _row(str(folder), env, None).difficulty
    assert entry.get('difficulty') == word


def test_registered_it_is_listed_as_unmeasured_and_is_the_same_gym(
    tmp_path: Path, registry_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    words = {'silent': None, 'unmeasured': 'unmeasured', 'hard': 'hard'}
    gyms = [_gym(tmp_path, word, name=name) for name, word in words.items()]
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'register', *map(str, gyms)])
    main()

    entries = [e for e in registry.list_environments() if e.get('benchmark') == 'local']
    shown = {entry['path']: summarize(entry, []).difficulty for entry in entries}
    assert shown == {
        'local/silent': 'unmeasured', 'local/unmeasured': 'unmeasured', 'local/hard': 'hard',
    }  # fmt: skip
    for gym in gyms:
        by_id, by_folder = load_environment(f'local/{gym.name}'), load_environment_dir(gym)
        assert environment_sha256(by_id) == environment_sha256(by_folder)
        # A gym outside the registry has a page too.
        assert _row(str(gym), by_folder, None).difficulty == shown[f'local/{gym.name}']
    listed = {registry.entry_label(entry) for entry in registry.suite_entries('unmeasured')}
    assert {'local/silent', 'local/unmeasured'} <= listed
    assert 'local/hard' not in listed


@pytest.mark.parametrize(
    ('word', 'written'), [(None, None), ('unmeasured', None), ('medium', 'medium')]
)
@pytest.mark.parametrize('kind', ['function', 'multi-turn'])
def test_an_export_makes_no_word_up(
    tmp_path: Path, word: str | None, written: str | None, kind: Kind
) -> None:
    env = load_environment_dir(_gym(tmp_path, word, kind))
    task = tomllib.loads((export_environment(env, tmp_path / 'out') / 'task.toml').read_text())
    assert task['metadata'].get('difficulty') == written
    assert task['metadata']['category'] == 'coding'


def test_an_environment_made_in_python_states_none_either(tmp_path: Path) -> None:
    env = Environment(name='made', task='Print 1.', verifier_code='return 1.0')
    task = tomllib.loads((export_environment(env, tmp_path) / 'task.toml').read_text())
    assert 'difficulty' not in task['metadata']
    session = MultiTurnEnvironment(name='s', task='t', final_verifier_code='print(1)')
    assert 'difficulty' not in registry.entry_fields(session)


def _rows(*bands: str, **stopped: int) -> list[dict]:
    """A finished task in each of the *bands*, with three verdicts. *stopped* says how many of these
    are zeros because the model stopped before an answer, and why it did."""
    row = {'task_id': 'cut-off', 'valid': 3, 'policy_failures': stopped}
    row |= {'attempts': [{'effort': 'max'}] * 3}
    return [row | {'band': band} for band in bands]


@pytest.mark.parametrize(
    ('bands', 'words'),
    [
        (('solved',), 'easy'),
        (('learnable',), 'medium'),
        (('out_of_reach', 'out_of_reach', 'unmeasured'), 'hard'),
        (('flat_partial',), 'hard'),
        (
            ('learnable', 'solved', 'learnable', 'unmeasured'),
            'easy where it says solved (1), medium where it says learnable (2)',
        ),
    ],
)
def test_a_screen_ends_with_the_word_that_fits(bands: tuple[str, ...], words: str) -> None:
    assert difficulty_line(_rows(*bands), 'some-model') == (
        f'Difficulty, going by some-model: {words}. To let a gym say so, put the word into its '
        'metadata.json before you approve it.'
    )


def test_a_task_of_harbors_has_no_metadata_to_put_it_into() -> None:
    line = difficulty_line(_rows('learnable'), 'some-model', harbor=True)
    assert line == 'Difficulty, going by some-model: medium.'


_NO_ANSWER = 'not measured because the model finished no answer'


@pytest.mark.parametrize(
    ('stopped', 'words'),
    [
        ({'output_limit': 3}, _NO_ANSWER),
        ({'output_limit': 2, 'refusal': 1}, _NO_ANSWER),
        ({'output_limit': 2}, 'hard'),  # The third answer was wrong.
    ],
)
def test_a_task_is_not_hard_because_no_answer_came(stopped: dict[str, int], words: str) -> None:
    rows = _rows('out_of_reach', **stopped)
    line = difficulty_line(rows, 'some-model', harbor=True, effort='high')
    assert line == f'Difficulty, going by some-model at effort high: {words}.'


def test_a_task_without_an_answer_stands_beside_those_that_were_measured() -> None:
    unanswered = _rows('out_of_reach', output_limit=3)
    assert difficulty_line([*unanswered, *_rows('solved', 'solved')], 'some-model') == (
        f'Difficulty, going by some-model: easy where it says solved (2), {_NO_ANSWER}: cut-off. '
        'Try --effort high. To let a gym say so, put the word into its metadata.json before you '
        'approve it.'
    )
    line = difficulty_line([*unanswered, *_rows('out_of_reach')], 'some-model', agent='codex')
    assert f' hard where it says out_of_reach (1), {_NO_ANSWER}: cut-off. To let ' in line


def test_a_screen_that_measured_nothing_has_no_word() -> None:
    assert difficulty_line(_rows('unmeasured'), 'some-model') is None
    assert difficulty_line(_rows('unmeasured', output_limit=3), 'some-model') is None
    assert difficulty_line([], 'some-model') is None
