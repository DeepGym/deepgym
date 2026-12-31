"""``deepgym build --request``: the agent gets the words of a request, and the build keeps them."""

import os
import shlex
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.factory.build_record import NoGymError
from deepgym.factory.build_store import load_builds
from deepgym.factory.builder import build
from deepgym.factory.builder_request import _PAGE, Request, read_request
from deepgym.factory.builder_steps import _GUIDE
from tests import test_builder
from tests.test_docs_links import _missing

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_WORDS = (
    'Dates before 1970 fail\r\n\n`parse("1969-12-31")` raises OverflowError \u2014 it should not.\n'
)


def test_the_words_of_a_file_come_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / 'my issue.md'
    file.write_bytes(_WORDS.encode())
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for typed in ('my issue.md', '~/my issue.md'):
        assert read_request(typed) == Request(_WORDS, typed, str(file))


def test_a_pipe_of_the_shell_is_no_file_to_start_again_from() -> None:
    """As `--request <(gh issue view ...)` hands it over."""
    reader, writer = os.pipe()
    os.write(writer, _WORDS.encode())
    os.close(writer)
    try:
        assert read_request(f'/dev/fd/{reader}') == Request(_WORDS, 'a pipe')
    finally:
        os.close(reader)


@pytest.mark.parametrize(
    'words',
    [
        'Dates before 1970 fail.',
        _WORDS,
        '~ is not expanded in dates',
        'A dead link.\nSee docs/a.md',
    ],
)
def test_what_names_no_file_is_the_request_itself(words: str) -> None:
    assert read_request(words) == Request(words, 'the command line')


@pytest.mark.parametrize(
    ('words', 'said'),
    [
        ('It fails.\n', '2 words from issue.md, "It fails."'),
        # An issue is what anybody wrote: it moves no cursor here.
        ('A\x1b[2J  tab\tand\r\n line' + ' more' * 20, '24 words from issue.md, "A[2J tab and'),
    ],
    ids=['short', 'long'],
)
def test_the_note_shows_how_the_words_begin(words: str, said: str) -> None:
    note = Request(words, 'issue.md').note()
    assert note.startswith(f'Request: {said}') and note.isprintable() and len(note) < 100
    assert note.endswith(' ..."') is (len(words) > 60)


_NO_FILE = (
    'reads as the name of a file, and there is no such file. DeepGym fetches no issue. Write '
)


@pytest.mark.parametrize(
    ('given', 'said'),
    [
        ('isue.md', f"'isue.md' {_NO_FILE}"),
        ('my issues/143.MD', f"'my issues/143.MD' {_NO_FILE}"),
        ('see my isue.txt', f"'see my isue.txt' {_NO_FILE}"),
        ('#77', f"'#77' {_NO_FILE}"),
        ('https://github.com/o/r/issues/77', f"'https://github.com/o/r/issues/77' {_NO_FILE}"),
        ('', '--request is empty.'),
        ('An odd \udcff byte', '--request holds a byte that is not text in UTF-8.'),
        ('empty.md', '--request empty.md is empty.'),
        ('picture.png', '--request picture.png is not a text file in UTF-8.'),
        ('issues', '--request issues is a folder.'),
        pytest.param(
            'locked.md',
            '--request locked.md cannot be read: Permission denied.',
            marks=pytest.mark.skipif(os.geteuid() == 0, reason='root reads any file'),
        ),
    ],
)
def test_a_request_without_words_is_wrong_usage_and_starts_nothing(
    given: str,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    (tmp_path / 'empty.md').write_text(' \n')
    (tmp_path / 'picture.png').write_bytes(b'\x89PNG\r\n')
    (tmp_path / 'locked.md').touch(mode=0)
    (tmp_path / 'issues').mkdir()
    _agent_that('', tmp_path, monkeypatch)
    ready = Mock()
    monkeypatch.setattr('deepgym.factory.builder.check_ready', ready)
    command = ['build', 'source', '--agent', 'claude', '--out', 'out', '--request', given]
    monkeypatch.setattr(sys, 'argv', ['deepgym', *command])

    with pytest.raises(SystemExit) as ended:
        main()

    assert ended.value.code == 2 and said in capsys.readouterr().err
    ready.assert_not_called()  # Nor is a sandbox started for it.
    assert not (tmp_path / 'out').exists() and not load_builds(builds_dir)


def test_the_page_that_a_refusal_names_has_that_part() -> None:
    page, _, part = _PAGE.partition('#')
    assert not _missing(Path(), page) and part == 'the-request'
    text = Path(__file__).parents[1] / 'docs' / 'authoring' / Path(page).name
    assert '\n### The request\n' in text.read_text(encoding='utf-8')


def test_without_one_the_guide_lets_the_agent_write_it_for_records_too() -> None:
    guide = ' '.join(_GUIDE.read_text(encoding='utf-8').split())
    (said,) = (part for part in guide.split('. ') if 'write the request yourself' in part)

    assert "a repository's history holds only the fix, or a dataset holds no words of" in said
    assert said.endswith('and say in `SOURCE.md` that you wrote it')


@pytest.mark.parametrize(
    ('agent', 'given', 'origin'),
    [
        ('claude', 'issue.md', 'issue.md'),
        ('codex', 'issue.md', 'issue.md'),
        ('claude', _WORDS, 'the command line'),
    ],
    ids=['claude', 'codex', 'text'],
)
def test_the_agent_gets_the_words_and_the_build_keeps_a_copy_of_its_own(
    agent: str,
    given: str,
    origin: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    """The agent can write in its workspace, so the copy to start again from is another one. A
    person starts again from their own file, which they may have corrected."""
    _agent_that('asked.write_text("Changed by the agent")', tmp_path, monkeypatch, agent)
    (tmp_path / 'issue.md').write_bytes(_WORDS.encode())

    with pytest.raises(NoGymError) as ended:
        build('source', agent, tmp_path / 'out', headless=True, mode='docker', request=given)

    assert (tmp_path / 'out' / 'got.txt').read_bytes() == _WORDS.encode()
    assert 'The request to build it from is in REQUEST.md. ' in _prompt(tmp_path)
    assert f'Request: 11 words from {origin}, "Dates before' in capsys.readouterr().out
    (record,) = load_builds(builds_dir)
    assert Path(record.request).is_relative_to(builds_dir.resolve() / record.id)
    assert read_request(record.request).words == _WORDS
    assert record.arguments(headless=True)[-2:] == ['--request', record.request]
    named = record.request if given == _WORDS else str(tmp_path / 'issue.md')
    assert ended.value.following.endswith(shlex.join(['--request', named]))


def test_a_build_without_a_request_says_nothing_of_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    _agent_that('', tmp_path, monkeypatch)
    with pytest.raises(NoGymError) as ended:
        build('source', 'claude', tmp_path / 'out', headless=True, mode='docker')
    assert (tmp_path / 'out' / 'got.txt').read_text() == 'no request'
    said = capsys.readouterr().out + _prompt(tmp_path) + ended.value.following
    assert 'Request' not in said and '--request' not in said and 'REQUEST.md' not in said


def _agent_that(
    does: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: str = 'claude'
) -> None:
    """Put a CLI on the PATH that notes its prompt and the request it finds, then *does* that."""
    fake = tmp_path / 'bin' / agent
    fake.parent.mkdir()
    fake.write_text(
        f'#!{sys.executable}\nimport sys\nfrom pathlib import Path\n'
        'asked = Path("REQUEST.md")\n'
        'got = asked.read_bytes() if asked.exists() else b"no request"\n'
        'Path("got.txt").write_bytes(got)\n'
        f'Path("prompt.txt").write_text(sys.argv[-1])\n{does}\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv('PATH', os.pathsep.join([str(fake.parent), os.environ['PATH']]))
    monkeypatch.setenv('ANTHROPIC_API_KEY' if agent == 'claude' else 'OPENAI_API_KEY', 'made-up')
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')
    (tmp_path / 'source').mkdir()
    monkeypatch.chdir(tmp_path)


def _prompt(tmp_path: Path) -> str:
    return (tmp_path / 'out' / 'prompt.txt').read_text()
