"""A word for a gym's difficulty that was written between two runs, as ``deepgym screen`` advises,
does not keep ``deepgym compare`` from comparing them. Any other change still does."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from deepgym import compare_files
from deepgym.cli import main
from deepgym.compare import Attempt, compare
from deepgym.compare_files import gym_here, with_any_difficulty, with_names_of
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.registry import entry_fields, load_environment_dir, register_benchmark
from deepgym.screen_tasks import resolve_screen_tasks
from deepgym.traces.schema import environment_sha256
from tests.test_cli_compare import _screen


def _write(gym: Path, **changed: object) -> None:
    path = gym / 'metadata.json'
    metadata = json.loads(path.read_text()) | changed
    path.write_text(json.dumps({key: said for key, said in metadata.items() if said is not None}))


def _screened(gym: Path) -> Attempt:
    """An attempt of a screen of *gym* as it is now."""
    ((task, env),) = resolve_screen_tasks([str(gym)]).items()
    return _attempt(task, environment_sha256(env))


def _attempt(key: str, fingerprint: str | None) -> Attempt:
    return Attempt(key=key, score=1.0, has_verdict=True, solved=True, fingerprint=fingerprint)


def _compared(a: Attempt, b: Attempt) -> tuple[str, list[str]]:
    """What becomes of the first task, and which gyms were only given another word."""
    one, other, reworded = with_any_difficulty([a], [b])
    return compare(one, with_names_of(one, other)).tasks[0].status, reworded


@pytest.mark.parametrize('kind', ['function', 'multi-turn'])
@pytest.mark.parametrize(
    ('before', 'after'), [('unmeasured', 'hard'), (None, 'easy'), ('easy', 'medium')]
)
def test_a_word_that_was_written_in_between_changes_nothing(
    tmp_path: Path, kind: Kind, before: str | None, after: str
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    _write(gym, difficulty=before)
    a = _screened(gym)
    _write(gym, difficulty=after)
    b = _screened(gym)
    assert a.fingerprint != b.fingerprint

    assert _compared(a, b) == _compared(b, a) == ('compared', [str(gym.resolve())])
    # Later on, too, and on a machine that has the folder somewhere else.
    _write(gym, difficulty='hard')
    elsewhere = b.model_copy(update={'key': '/elsewhere/gym'})
    assert _compared(a, elsewhere)[0] == 'compared'
    assert _compared(b, elsewhere) == ('compared', [])  # Here it has the word that it had there.


@pytest.mark.parametrize('what', ['tags', 'grader', 'gone'])
def test_any_other_change_still_makes_it_another_gym(tmp_path: Path, what: str) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    a = _screened(gym)
    _write(gym, difficulty='hard', **({'tags': ['new']} if what == 'tags' else {}))
    if what == 'grader':
        with (gym / 'verifier.py').open('a') as verifier:
            verifier.write('\n# Stricter.\n')
    b = _screened(gym)
    if what == 'gone':
        shutil.rmtree(gym)

    assert _compared(a, b) == ('changed', [])


def test_the_same_word_on_both_sides_is_not_looked_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compare_files, 'gym_here', pytest.fail)
    assert _compared(_attempt('t', 'x'), _attempt('t', 'x')) == ('compared', [])


def test_traces_name_a_gym_by_its_name(tmp_path: Path, registry_cache: Path) -> None:
    gym = scaffold('gym', 'multi-turn', tmp_path)
    register_benchmark('local', [gym], entry_fields(load_environment_dir(gym)))
    _write(gym, max_steps=5)
    key = json.dumps(['local/gym', 0])

    def ran(word: str, limit: int | None) -> Attempt:
        _write(gym, difficulty=word)
        env = load_environment_dir(gym).model_copy(update={'max_steps': limit})
        return _attempt(key, environment_sha256(env))

    assert _compared(ran('easy', 5), ran('hard', 5)) == ('compared', [key])
    assert _compared(ran('easy', None), ran('hard', None)) == ('compared', [key])  # from screens
    assert _compared(ran('easy', 5), ran('hard', None))[0] == 'changed'


def test_what_cannot_be_looked_up_is_not_here(tmp_path: Path, registry_cache: Path) -> None:
    """It ends no comparison: that says only what it would say on another machine."""
    gym = scaffold('gym', 'function', tmp_path)
    register_benchmark('mine', [gym], entry_fields(load_environment_dir(gym)))
    assert gym_here('mine/gym')
    (gym / 'verifier.py').write_bytes(b'\xff')
    (registry_cache / 'mine/registry.json').write_bytes(b'\xff')

    for key in ('mine/gym', 'mine'):
        assert gym_here(key) is None
        assert _compared(_attempt(key, 'x'), _attempt(key, 'y')) == ('changed', [])


def test_no_file_is_run_to_find_a_gym(tmp_path: Path) -> None:
    script = tmp_path / 'envs.py'
    script.write_text('raise SystemExit("it ran")\n')
    assert gym_here(f'{script}:GYM') is None
    assert [gym_here(key) for key in ('no such gym', '[null, 0, "x"]', '["gone", 0]')] == [None] * 3


def test_the_command_says_so_and_where_to_look_if_the_gym_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gym, reports = scaffold('gym', 'function', tmp_path), []
    monkeypatch.chdir(tmp_path)
    for model, word in (('small', 'unmeasured'), ('large', 'hard')):
        _write(gym, difficulty=word)
        attempt = _screened(gym)
        report = Path(_screen(model, {attempt.key: (1, 2)}))
        report.write_text(report.read_text().replace(f'hash of {gym}', attempt.fingerprint))
        reports.append(str(report))

    def said() -> tuple[int, str]:
        monkeypatch.setattr(sys, 'argv', ['deepgym', 'compare', *reports])
        try:
            main()
        except SystemExit as exc:
            return exc.code, capsys.readouterr().out
        return 0, capsys.readouterr().out

    code, out = said()
    assert code == 0 and 'did equally well' in out and 'Left out' not in out
    assert out.endswith(f', as only the difficulty was changed in between: {gym}\n')

    shutil.rmtree(gym)
    code, out = said()
    assert code == 2 and 'Nothing was compared' in out
    assert f'Not found on this machine: {gym}. If only the difficulty was changed' in out
