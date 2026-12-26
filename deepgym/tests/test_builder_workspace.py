"""The agent leaves one gym, and can set another aside without a command."""

from pathlib import Path

import pytest

from deepgym.factory.builder_workspace import SET_ASIDE, SeveralGymsError, only_gym


@pytest.fixture
def envs(tmp_path: Path) -> Path:
    folder = tmp_path / 'envs'
    for name in ('patch_gym', 'function_gym'):
        (folder / name).mkdir(parents=True)
    return folder


def test_a_gym_set_aside_leaves_the_other_one_to_check(envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_text('Its patch cannot be graded here.\nMore.\n')
    gym, aside = only_gym(envs)
    assert gym == envs / 'function_gym'
    assert aside == {'patch_gym': 'Its patch cannot be graded here.'}
    assert (envs / 'patch_gym').is_dir()  # The person can still read it.


def test_two_gyms_with_none_set_aside_are_named_and_refused(envs: Path) -> None:
    with pytest.raises(SeveralGymsError, match=r'2 gyms under .*: function_gym, patch_gym\. A'):
        only_gym(envs)


def test_every_gym_set_aside_leaves_none_and_says_why(envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_text('Its patch cannot be graded here\nMore.\n')
    (envs / 'function_gym' / SET_ASIDE).write_text('')
    with pytest.raises(ValueError) as none:
        only_gym(envs)
    assert str(none.value) == (
        'The agent set aside every gym it wrote, so there is nothing to check. function_gym: no '
        'reason given; patch_gym: Its patch cannot be graded here.'
    )


def test_no_gym_at_all_is_said_with_the_folder(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as none:
        only_gym(tmp_path)
    assert str(none.value) == (
        f'The agent left no gym in {tmp_path}, so there is nothing to check.'
    )


def test_a_link_sets_no_gym_aside(envs: Path, tmp_path: Path) -> None:
    """The builder reads the file outside the agent's sandbox, so it follows no link out of it."""
    outside = tmp_path / 'login.txt'
    outside.write_text('a secret of the host')
    (envs / 'patch_gym' / SET_ASIDE).symlink_to(outside)
    with pytest.raises(SeveralGymsError) as refused:
        only_gym(envs)
    assert 'secret' not in str(refused.value)


def test_a_reason_cannot_steer_the_terminal(envs: Path) -> None:
    (envs / 'patch_gym' / SET_ASIDE).write_bytes(b'\x1b[2Jweak \xff grader\x07\n')
    _, aside = only_gym(envs)
    assert aside == {'patch_gym': '[2Jweak \ufffd grader'}
