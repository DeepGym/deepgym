"""A command that DeepGym prints can hold names out of a gym's files, and somebody else may have
made the gym. So each name is one argument of the command, whatever is in it."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym.cli_sets import check_set
from deepgym.registry import harbor_tasks_in, register_benchmark
from tests.test_factory import _cli
from tests.test_qa_answers import _FIVE, _ZERO, _answers
from tests.test_qa_answers import gym as gym  # As the fixture of the kept answers has it.

_ODD = 'sums; echo x'


@pytest.mark.usefixtures('registry_cache')
def test_a_name_is_one_argument_of_a_printed_command(
    gym: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    register_benchmark('theirs', [gym.rename(tmp_path / _ODD)], {})
    theirs, right = f'theirs/{_ODD}', tmp_path / _ODD / 'controls/must_pass' / f'{_ODD}.py'
    right.parent.mkdir(parents=True)
    right.write_text(f'# settled by Ada on 2027-01-01 (task 12345678): why\n{_ZERO}')

    _cli('qa', theirs, '--reruns', '0', '--answers', str(_answers(tmp_path / 'a', five=_FIVE)))
    _cli('settle', theirs, 'five', '--as', 'open', '--by', 'Ada', '--why', 'it is')
    check_set([theirs], 'local', None)

    said = capsys.readouterr().out
    assert f": deepgym settle '{theirs}' a/five.py --as wrong --by NAME --why TEXT\n" in said
    assert f"Settle it again: deepgym settle ENV 'must_pass/{_ODD}.py'" in said
    assert f"\nNext: deepgym qa '{theirs}'\n" in said
    assert said.endswith(f": deepgym check '{theirs}' --mode local\n")


def test_a_task_in_a_folder_of_them_is_one_too(tmp_path: Path) -> None:
    for name in (_ODD, 'totals'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'task.toml').touch()

    assert harbor_tasks_in(tmp_path).endswith(f" use NAME, or NAME/'{_ODD}' for one")
