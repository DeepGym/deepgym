"""A word for a gym's difficulty that was written between two runs, as ``deepgym screen`` advises,
does not keep ``deepgym compare`` from comparing them. Any other change still does."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from deepgym import compare_files
from deepgym.compare import Attempt, compare
from deepgym.compare_files import gym_here, with_any_difficulty, with_names_of
from deepgym.factory.scaffold import Kind, scaffold
from deepgym.registry import entry_fields, load_environment_dir, register_benchmark
from deepgym.screen_tasks import resolve_screen_tasks
from deepgym.traces.schema import environment_sha256
from tests.test_cli_compare import Said, _screen, said  # noqa: F401
from tests.test_harbor import HELLO


def _write(gym: Path, **changed: object) -> None:
    path = gym / 'metadata.json'
    metadata = json.loads(path.read_text()) | changed
    path.write_text(json.dumps({key: it for key, it in metadata.items() if it is not None}))


def _screened(gym: Path) -> Attempt:
    """An attempt of a screen of *gym* as it is now."""
    ((task, env),) = resolve_screen_tasks([str(gym)]).items()
    return _attempt(task, environment_sha256(env))


def _attempt(key: str, fingerprint: str | None) -> Attempt:
    return Attempt(key=key, score=1.0, has_verdict=True, solved=True, fingerprint=fingerprint)


def _compared(a: Attempt, b: Attempt) -> tuple[str, list[str]]:
    """What becomes of the first task, and which gyms were only given another word."""
    one, other, reworded, _ = with_any_difficulty([a], [b])
    return compare(one, with_names_of(one, other)).tasks[0].status, reworded


def _two_screens(gym: Path, *, judged: bool = True) -> list[str]:
    """The reports of two screens here, between which *gym* got a word. The second has no verdict
    if it was not *judged*."""
    reports = []
    for model, word, ok in (('small', 'unmeasured', True), ('large', 'hard', judged)):
        _write(gym, difficulty=word)
        attempt = _screened(gym)
        report = Path(_screen(model, {attempt.key: (1, 2) if ok else (0, 0)}, lacking=not ok))
        report.write_text(report.read_text().replace(f'hash of {gym}', attempt.fingerprint))
        reports.append(str(report))
    return reports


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
    *_, unknown = with_any_difficulty([a], [b])
    assert unknown == ([a.key] if what == 'gone' else [])


def test_a_copy_that_is_still_here_tells_of_one_that_is_gone(tmp_path: Path) -> None:
    gone, here = (scaffold('gym', 'function', tmp_path / place) for place in ('a', 'b'))
    before = [_screened(gone), _screened(here)]
    _write(here, difficulty='hard')
    with (gone / 'verifier.py').open('a') as verifier:
        verifier.write('\n# Stricter.\n')
    after = [_screened(gone), _screened(here)]
    shutil.rmtree(gone)

    one, other, reworded, unknown = with_any_difficulty(before, after)

    assert [task.status for task in compare(one, other).tasks] == ['changed', 'compared']
    assert str(here.resolve()) in reworded and not unknown


def test_a_changed_harbor_task_was_changed_in_more_than_its_word(tmp_path: Path) -> None:
    """Its hash holds no word, so nobody has to look for it as it was."""
    task = shutil.copytree(HELLO, tmp_path / 'hello')
    assert with_any_difficulty([_attempt(str(task), 'x')], [_attempt(str(task), 'y')])[2:] == (
        [],
        [],
    )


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


def test_both_sides_can_have_run_before_and_after(tmp_path: Path) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    before = _screened(gym)
    _write(gym, difficulty='hard')
    ran = [before, _screened(gym)]

    one, other, reworded, _ = with_any_difficulty(ran, ran)

    assert compare(one, other).tasks[0].status == 'compared' and reworded == [before.key]


def test_no_gym_is_looked_for_below_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report of another machine can name a folder that is something else here, such as a home."""
    scaffold('gym', 'function', tmp_path / 'home')
    monkeypatch.setattr('os.walk', pytest.fail)
    assert gym_here(str(tmp_path / 'home')) is None


def test_no_file_is_run_to_find_a_gym(tmp_path: Path) -> None:
    script = tmp_path / 'envs.py'
    script.write_text('raise SystemExit("it ran")\n')
    assert gym_here(f'{script}:GYM') is None
    assert [gym_here(key) for key in ('no such gym', '[null, 0, "x"]', '["gone", 0]')] == [None] * 3


def test_the_command_says_so_and_where_to_look_if_nothing_here_can_tell(
    tmp_path: Path,
    said: Said,  # noqa: F811
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    reports = _two_screens(gym)

    code, out, _ = said('compare', *reports)
    assert code == 0 and 'did equally well' in out and 'Left out' not in out
    assert out.endswith(f', as only the difficulty was changed in between: {gym}\n')

    unknown = f'Not here as it was in either run: {gym}. If only the difficulty was changed'
    # Changed once more, after both runs: here the two are as strange as if the gym was gone.
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write('# later\n')
    code, out, _ = said('compare', *reports)
    assert code == 2 and 'Nothing was compared' in out and unknown in out

    shutil.rmtree(gym)
    code, out, _ = said('compare', *reports)
    assert code == 2 and 'Nothing was compared' in out and unknown in out

    # The same if each of the runs saw both words.
    lines = [Path(report).read_text().splitlines() for report in reports]
    for report, (header, _, summary) in zip(reports, lines, strict=True):
        Path(report).write_text('\n'.join([header, lines[0][1], lines[1][1], summary]))
    code, out, _ = said('compare', *reports)
    assert code == 2 and 'more than one version of the gym' in out and unknown in out

    # What a Python file defines is not looked up, so nobody is sent to look for it elsewhere.
    for report in map(Path, reports):
        report.write_text(report.read_text().replace(str(gym), f'{tmp_path}/envs.py:GYM'))
    code, out, _ = said('compare', *reports)
    assert code == 2 and 'envs.py:GYM' in out and 'Not here' not in out


def test_only_what_was_compared_is_called_so(tmp_path: Path, said: Said) -> None:  # noqa: F811
    gym = scaffold('gym', 'function', tmp_path)
    code, out, _ = said('compare', *_two_screens(gym, judged=False))
    assert code == 2 and 'Left out, no verdict in A or none in B' in out
    assert 'Compared all the same' not in out
