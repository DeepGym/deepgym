"""``deepgym check`` takes the name of a registered environment, as ``run`` and ``qa`` do."""

from pathlib import Path

import pytest

from deepgym.registry import environment_dir
from tests.test_factory import _cli
from tests.test_qa_mutants import needs_sandbox


@needs_sandbox
@pytest.mark.parametrize('name', ['fizzbuzz', 'local/my_gym', 'my_gym'])
def test_a_registered_environment_is_checked_by_its_name(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    registry_cache: Path,
) -> None:
    assert _cli('new', 'my_gym', '--kind', 'function', '--dir', str(tmp_path)) == 0
    assert _cli('register', str(tmp_path / 'my_gym')) == 0
    capsys.readouterr()

    assert _cli('check', name) == 0

    out = capsys.readouterr().out
    assert out.startswith(f'Using the folder {environment_dir(name)}\n')
    assert out.rstrip().endswith('result: PASS')


def test_a_folder_here_is_checked_before_an_environment_of_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As it was before a name could be given: no script gets another gym than its own."""
    (tmp_path / 'fizzbuzz').mkdir()
    monkeypatch.chdir(tmp_path)
    assert _cli('check', 'fizzbuzz') == 2
    out, err = capsys.readouterr()
    assert out == '' and err.startswith(f'Error: {tmp_path}/fizzbuzz is no gym: ')


@pytest.mark.parametrize(
    ('name', 'said'),
    [
        ('no_such', 'no_such is neither a folder here nor a registered environment. Run deepgym '),
        ('./no_such', './no_such is neither a folder here nor a registered environment. '),
        ('terminal_bench_2', 'terminal_bench_2 is built in code and has no folder to check'),
        ('debug_fix', "Environment 'debug_fix' is not loadable."),
    ],
)
def test_a_name_without_a_folder_to_check_is_an_error(
    name: str, said: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli('check', name) == 2
    out, err = capsys.readouterr()
    assert out == '' and err.startswith(f'Error: {said}')
