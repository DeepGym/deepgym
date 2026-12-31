"""What an agent decided or left open is shown to the person who approves its gym."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.factory import builder_steps
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.factory.open_points import open_points
from deepgym.qa.report import QAStatus
from tests.build_records import a_report
from tests.test_builder_request import _agent_that
from tests.test_factory import _cli

_NOTE = """# Source of envs/ledger

From commit 3a5f086. The person has to check before you approve it.

## Check before you approve

- An empty amount: the task leaves it open, so 0 and None both pass.\x1b[2J
- I wrote the request myself, with made\u200b-up.
"""
_SHOWN = (
    '> - An empty amount: the task leaves it open, so 0 and None both pass.[2J\n'
    '> - I wrote the request myself, with [REDACTED].\n'
)
_LEAVES = f"""Path('envs/ledger').mkdir()
Path('envs/ledger/task.md').touch()
Path('SOURCE.md').write_text({_NOTE!r})
"""
_LOCAL = ('--mode', 'local', '--unsafe-local-qa')


@pytest.mark.usefixtures('bare_host')
@pytest.mark.parametrize('headless', [True, False])
@pytest.mark.parametrize(('status', 'code'), [('pass', 0), ('fail', 1), ('inconclusive', 2)])
def test_a_build_shows_what_its_agent_left_to_check(
    status: QAStatus,
    code: int,
    headless: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    """Whatever the verdict is, above it, and with nothing changed by it."""
    _agent_that(_LEAVES, tmp_path, monkeypatch)
    monkeypatch.setattr('deepgym.factory.builder.wait_for_enter', lambda: None)
    monkeypatch.setattr('deepgym.factory.builder.gate_build', lambda *_, **__: a_report(status))
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    how = [*_LOCAL, *(['--headless'] if headless else [])]

    assert _cli('build', 'source', '--agent', 'claude', *how) == code

    out = capfd.readouterr().out
    (record,) = load_builds(builds_dir)
    note = Path(record.gym_path).parent.parent / 'SOURCE.md'
    first = f'\n\nCheck this before you approve the gym. The agent wrote it in {note}:\n\n'
    assert f'{first}{_SHOWN}\nGate {"passed" if code == 0 else record.report.status}' in out
    assert record.exit_code == code and note.read_text() == _NOTE


@pytest.mark.usefixtures('bare_host')
@pytest.mark.parametrize(
    ('stops', 'code'),
    [(GateNotRunError('Docker does not answer.'), 2), (ValueError('The gym changed.'), 1)],
    ids=['an outage', 'a gym that the gate cannot take'],
)
def test_the_list_comes_without_a_verdict_too(
    stops: Exception,
    code: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    """Whoever runs QA again later, and approves the gym then, does not see this build any more."""
    _agent_that(_LEAVES, tmp_path, monkeypatch)
    monkeypatch.setattr('deepgym.factory.builder.gate_build', Mock(side_effect=stops))

    assert _cli('build', 'source', '--agent', 'claude', '--headless', *_LOCAL) == code

    out, err = capfd.readouterr()
    assert out.endswith(f'/SOURCE.md:\n\n{_SHOWN}') and f'Error: {stops}\nNext' in err


@pytest.mark.usefixtures('bare_host')
def test_nothing_is_read_where_the_agent_can_still_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    """A link in the workspace can lead to any file of the person's. No gym is copied out then."""
    private = tmp_path / 'private.md'
    private.write_text(_NOTE)
    link = f"Path('SOURCE.md').unlink()\nPath('SOURCE.md').symlink_to({str(private)!r})"
    _agent_that(_LEAVES + link, tmp_path, monkeypatch)

    assert _cli('build', 'source', '--agent', 'claude', '--headless', *_LOCAL) == 1

    out, err = capfd.readouterr()
    assert 'Could not copy the gym out of ' in err and 'An empty amount' not in out + err


@pytest.mark.parametrize(
    ('text', 'shown'),
    [
        (
            '# Source\n\n### CHECK BEFORE YOU APPROVE this gym\none\n\n# More\n',
            '> one\n>\n> # More',
        ),
        ('## Check before you approve\r\n\r\n- Nothing.\r\n', '> - Nothing.'),
        ('## Check before you approve\n\n', ''),
        ('Check before you approve that this\nis no heading.\n', ''),
        ('', ''),
        (None, ''),
    ],
    ids=['whole', 'nothing to check', 'an empty list', 'no heading', 'an empty file', 'no file'],
)
def test_the_list_is_shown_whole_or_the_last_words_in_its_place(
    text: str | None, shown: str, tmp_path: Path
) -> None:
    note = tmp_path / 'SOURCE.md'
    if text is not None:
        note.write_bytes(text.encode())

    said = open_points(note, lambda value: value, 'I am done.\nLook at the dates.')

    if shown:
        assert said.partition(':\n\n')[2] == shown
    else:
        no_list = 'The agent left no list of what to check before you approve the gym.'
        notes = f' Its notes are in {note}.' if text else ''
        assert said == f'{no_list}{notes} It said last:\n\n> I am done.\n> Look at the dates.'
        assert open_points(note, lambda value: value, '') == f'{no_list}{notes}'  # In a terminal.


def test_the_guide_asks_for_the_list_that_a_build_shows(tmp_path: Path) -> None:
    guide = ' '.join(builder_steps._GUIDE.read_text(encoding='utf-8').split())
    _, _, asked = guide.partition('end `SOURCE.md` with the heading `')
    (tmp_path / 'SOURCE.md').write_text(f'{asked.partition("`")[0]}\n\n- Nothing.\n')

    said = open_points(tmp_path / 'SOURCE.md', lambda value: value, 'I am done.')

    assert said.endswith('/SOURCE.md:\n\n> - Nothing.')
