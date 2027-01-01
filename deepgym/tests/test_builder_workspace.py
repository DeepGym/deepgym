"""The agent leaves one gym, and can set another aside without a command."""

import os
import shutil
from pathlib import Path

import pytest

from deepgym.factory.builder_gate import deliver
from deepgym.factory.builder_workspace import SET_ASIDE, SeveralGymsError, only_gym
from deepgym.redaction import redactor
from tests.agents.test_trace_redaction import KEY

_SCRUB = redactor({'plainProviderKey'})


@pytest.fixture
def envs(tmp_path: Path) -> Path:
    folder = tmp_path / 'envs'
    for name in ('patch_gym', 'function_gym'):
        (folder / name).mkdir(parents=True)
        (folder / name / 'task.md').touch()
    return folder


def test_a_gym_set_aside_leaves_the_other_one_to_check(envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_text('Its patch cannot be graded here.\nMore.\n')
    gym, aside = only_gym(envs, _SCRUB)
    assert gym == envs / 'function_gym'
    assert aside == {'patch_gym': 'Its patch cannot be graded here.'}
    assert (envs / 'patch_gym').is_dir()  # The person can still read it.


def test_two_gyms_with_none_set_aside_are_named_and_refused(envs: Path) -> None:
    with pytest.raises(SeveralGymsError, match=r'2 gyms under .*: function_gym, patch_gym\. A'):
        only_gym(envs, _SCRUB)


def test_every_gym_set_aside_leaves_none_and_says_why(envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_text('Its patch cannot be graded here.\nMore.\n')
    (envs / 'function_gym' / SET_ASIDE).write_text('')
    with pytest.raises(ValueError) as none:
        only_gym(envs, _SCRUB)
    assert str(none.value) == (
        'The session ended and left no gym to check. The agent gave up function_gym: no reason '
        'given; patch_gym: Its patch cannot be graded here.'
    )


@pytest.mark.parametrize('left', ['.claude/.cc-writes', '__pycache__', 'scratch'])
def test_a_folder_with_nothing_of_a_gym_in_it_is_none(left: str, envs: Path) -> None:
    """Claude Code leaves a .claude in each folder where its shell has stood."""
    (envs / left).mkdir(parents=True)
    (envs / left / 'left.txt').touch()
    shutil.rmtree(envs / 'patch_gym')
    assert only_gym(envs, _SCRUB) == (envs / 'function_gym', {})
    shutil.rmtree(envs / 'function_gym')
    with pytest.raises(ValueError, match='left no gym in'):
        only_gym(envs, _SCRUB)


@pytest.mark.parametrize('left', ['.claude/.cc-writes', '.claude'])
@pytest.mark.parametrize('place', ['.', 'controls', 'repo/parse'])
def test_what_claude_code_leaves_in_a_gym_is_not_delivered(
    place: str, left: str, envs: Path
) -> None:
    (envs / 'function_gym' / place / left).mkdir(parents=True)

    gym = deliver(envs.parent, 'function_gym')

    assert (gym / place).is_dir() and not [*gym.rglob('.c*')]


@pytest.mark.parametrize(
    'file',
    [
        '.claude/settings.json',
        '.claude/.cc-writes',
        '.claude/.cc-writes/one',
        '.claude/more/one',
        '.cc-writes/one',
    ],
)
def test_what_somebody_put_there_is(file: str, envs: Path) -> None:
    path = envs / 'function_gym' / file
    path.parent.mkdir(parents=True)
    path.write_text('mine')
    (path.parent / 'empty').mkdir()

    gym = deliver(envs.parent, 'function_gym')

    assert (gym / file).read_text() == 'mine' and (gym / file).with_name('empty').is_dir()


@pytest.mark.parametrize('link', ['.claude', '.claude/.cc-writes', '.claude/more'])
def test_a_link_there_is_refused_as_anywhere(link: str, envs: Path, tmp_path: Path) -> None:
    path = envs / 'function_gym' / link
    path.parent.mkdir(exist_ok=True)
    path.symlink_to(tmp_path)

    with pytest.raises(ValueError, match='symlink'):
        deliver(envs.parent, 'function_gym')


@pytest.mark.parametrize('part', ['verifier.py', 'metadata.json'])
def test_a_gym_that_is_not_finished_counts(part: str, envs: Path) -> None:
    (envs / 'patch_gym' / 'task.md').rename(envs / 'patch_gym' / part)
    with pytest.raises(SeveralGymsError, match='2 gyms'):
        only_gym(envs, _SCRUB)


def test_a_gym_that_lies_too_deep_is_named(tmp_path: Path) -> None:
    """`deepgym new cents --dir envs` makes one there after a `cd envs`."""
    gym = tmp_path / 'envs' / 'cents'
    gym.mkdir(parents=True)
    (gym / 'task.md').touch()
    with pytest.raises(ValueError) as none:
        only_gym(tmp_path, _SCRUB)
    assert str(none.value) == (
        f'The session ended and left no gym in {tmp_path}. There is one in {gym}.'
    )


def test_a_link_beside_the_gym_is_refused_and_not_followed(envs: Path, tmp_path: Path) -> None:
    shutil.rmtree(envs / 'patch_gym')
    (envs / 'linked').symlink_to(tmp_path)
    with pytest.raises(SeveralGymsError, match='function_gym, linked'):
        only_gym(envs, _SCRUB)


@pytest.mark.skipif(os.geteuid() == 0, reason='root may enter every folder')
def test_a_gym_that_cannot_be_read_counts_and_the_gate_says_why(envs: Path) -> None:
    shutil.rmtree(envs / 'patch_gym')
    (envs / 'function_gym').chmod(0)
    try:
        assert only_gym(envs, _SCRUB) == (envs / 'function_gym', {})
    finally:
        (envs / 'function_gym').chmod(0o700)


def test_no_gym_at_all_is_said_with_the_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as none:
        only_gym(tmp_path, _SCRUB)
    assert str(none.value) == f'The session ended and left no gym in {tmp_path}.'


def test_a_link_sets_no_gym_aside(envs: Path, tmp_path: Path) -> None:
    """The builder reads the file outside the agent's sandbox, so it follows no link out of it."""
    outside = tmp_path / 'login.txt'
    outside.write_text('a secret of the host')
    (envs / 'patch_gym' / SET_ASIDE).symlink_to(outside)
    with pytest.raises(SeveralGymsError) as refused:
        only_gym(envs, _SCRUB)
    assert 'secret' not in str(refused.value)


def test_a_reason_cannot_steer_the_terminal(envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_bytes(b'\x1b[2Jweak \xff grader\x07\n')
    _, aside = only_gym(envs, _SCRUB)
    assert aside == {'patch_gym': '[2Jweak \ufffd grader'}


@pytest.mark.parametrize('key', ['plainProviderKey', KEY], ids=['known', 'by its form'])
@pytest.mark.parametrize('reason', ['It has {}.', 'It has my\u200b{}.', 'It has my\0{}.'])
def test_a_reason_shows_no_key(key: str, reason: str, envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_text(reason.format(key))
    _, aside = only_gym(envs, _SCRUB)
    assert aside['patch_gym'] in ('It has [REDACTED].', 'It has my[REDACTED].')

    (envs / 'function_gym' / SET_ASIDE).write_text('Too large.')  # Now it is a part of the error.
    with pytest.raises(ValueError, match='REDACTED') as none:
        only_gym(envs, _SCRUB)
    assert key not in str(none.value)
