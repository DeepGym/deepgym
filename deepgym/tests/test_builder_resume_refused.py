"""What ``deepgym build --resume`` refuses. It starts nothing then, and the build stays as it is."""

import errno
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partialmethod
from pathlib import Path
from shutil import rmtree

import pytest

from deepgym.factory.build_store import BuildLog, agent_home, new_build_id
from deepgym.factory.builder_preview import PREVIEW_DIR
from deepgym.factory.builder_process import left_cli
from deepgym.redaction import redactor
from tests import resume_stand_in, test_builder
from tests.build_records import AGENT_CRASH, a_build
from tests.resume_stand_in import STEP, Claude, stopped
from tests.test_factory import _cli

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude, gate = resume_stand_in.claude, resume_stand_in.gate
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_ONLY = 'cannot go on: only a --headless build of a new gym with --agent claude does.\nNext: '
_NOT_BEGUN = 'cannot go on: its agent had not begun, or its session is gone.\nNext: deepgym build '


def _left(claude: Claude, **fields: object) -> None:
    """A build of the kind that *fields* say has crashed in the workspace."""
    claude.out.mkdir()
    a_build(AGENT_CRASH, STEP, workspace=str(claude.out), **fields)


def _left_a_gym(claude: Claude) -> None:
    claude.works = [claude.leaves_a_gym]
    claude.built()


def _stopped_early(claude: Claude) -> None:
    claude.begins = False
    claude.built()


def _without_its_home(claude: Claude) -> None:
    claude.built()
    rmtree(agent_home(claude.builds, claude.record().id))


def _without_its_source(claude: Claude) -> None:
    claude.built()
    rmtree(claude.source)


def _envs_is(make: Callable[[Path], object]) -> Callable[[Claude], None]:
    """Something else has taken the place of the folder ``envs``."""

    def before(claude: Claude) -> None:
        claude.built()
        (envs := claude.out / 'envs').rmdir()
        make(envs)

    return before


@pytest.mark.parametrize(
    ('before', 'why'),
    [
        (lambda claude: None, 'There is no folder /'),
        (lambda claude: claude.out.mkdir(), 'No build has worked in /'),
        (_left_a_gym, 'cannot go on: it has left a gym.\nGate passed: ledger, 1 checks passed.'),
        (lambda claude: _left(claude, repair=True), f'{_ONLY}deepgym build --repair /src/repo '),
        (lambda claude: _left(claude, headless=False), f'{_ONLY}deepgym build /src/repo '),
        (lambda claude: _left(claude, agent='codex'), f'{_ONLY}deepgym build /src/repo '),
        (
            lambda claude: _left(claude, source_redacted=True),
            'the whole address of its source.\nNext: run the same command again',
        ),
        (_stopped_early, _NOT_BEGUN),
        (_without_its_home, _NOT_BEGUN),
        (_without_its_source, 'The source of this build is gone: /'),
        (_envs_is(Path.touch), '/out/envs is no folder of its own. Put '),
        (_envs_is(lambda envs: envs.symlink_to(envs.parent)), '/out/envs is no folder of its own.'),
        (_envs_is(lambda envs: envs.symlink_to('gone')), '/out/envs is no folder of its own.'),
    ],
    ids=[
        'no folder',
        'no build',
        'a gym',
        'a repair',
        'in a terminal',
        'codex',
        'a redacted source',
        'nothing done',
        'no session',
        'no source',
        'a file for its gyms',
        'a link for its gyms',
        'a link to nothing',
    ],
)
def test_a_build_that_cannot_go_on(
    before: Callable[[Claude], None],
    why: str,
    claude: Claude,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before(claude)
    starts = len(claude.starts)
    kept = {path: path.read_bytes() for path in claude.builds.rglob('*') if path.is_file()}

    assert claude.resumed() == 2

    said = capsys.readouterr().err.replace(f'DEEPGYM_BUILDS_DIR={claude.builds} ', '')
    assert why in said
    assert len(claude.starts) == starts
    now = {path: path.read_bytes() for path in claude.builds.rglob('*') if path.is_file()}
    assert now == kept


def test_a_build_that_has_done_nothing_is_not_told_to_go_on(
    claude: Claude, capsys: pytest.CaptureFixture[str]
) -> None:
    _stopped_early(claude)

    assert 'To go on with this build' not in capsys.readouterr().err


def test_a_build_that_still_runs(claude: Claude, capsys: pytest.CaptureFixture[str]) -> None:
    claude.built()
    capsys.readouterr()

    with BuildLog.start(claude.record().goes_on(), redactor(()), again=True):
        assert claude.resumed() == 2

    out, err = capsys.readouterr()
    assert (out, err) == ('', f'Error: The build in {claude.out} still runs\n')
    assert claude.resumed() == 0


def test_two_that_go_on_at_once(
    claude: Claude, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second one looked just before the first one began."""
    claude.built()
    ended, preview = claude.record(), claude.out / PREVIEW_DIR
    monkeypatch.setattr('deepgym.factory.builder_resume.load_builds', lambda folder: [ended])

    with BuildLog.start(ended.goes_on(), redactor(()), again=True):
        preview.mkdir(exist_ok=True)
        (preview / 'request').touch()
        assert claude.resumed() == 2

    assert f'Error: The build in {claude.out} still runs\n' in capsys.readouterr().err
    assert (preview / 'request').exists() and len(claude.starts) == 1


@contextmanager
def _runs(*arguments: str) -> Iterator[int]:
    """A program that has *arguments* and only waits, by its process number."""
    argv = [sys.executable, '-c', 'import time; print("up", flush=True); time.sleep(100)']
    with subprocess.Popen([*argv, *arguments], stdout=subprocess.PIPE) as program:
        try:
            assert program.stdout and program.stdout.readline()
            yield program.pid
        finally:
            program.kill()


def test_a_claude_code_that_outlived_its_build(
    claude: Claude, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.works.insert(1, stopped)
    claude.built()
    home, headless = (
        agent_home(claude.builds, claude.killed().id),
        ('--output-format', 'stream-json'),
    )
    settings = '{"denyRead": ["%s/auth.json"]}'

    with _runs(*headless, settings % home) as left, monkeypatch.context() as here:
        if Path('/proc/self/cmdline').exists():
            here.setenv('PATH', '')  # As in the many images that have no ps.
        assert claude.resumed() == 2

        said = capsys.readouterr().err
        assert f'its process {left} has ended, or end it with kill {left}\n' in said
        assert len(claude.starts) == 1

    # Neither a command of this build nor the Claude Code of another one is it.
    another = home.parent.with_name(new_build_id()) / home.name
    with _runs(f'{home}/a-command'), _runs(*headless, settings % another):
        assert claude.resumed() == 130


def test_no_process_is_named_where_nothing_lists_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr('os.path.exists', lambda path: False)  # There is no /proc.
    monkeypatch.setenv('PATH', str(tmp_path))
    assert left_cli(tmp_path) is None


@pytest.mark.skipif(not Path('/proc/self/cmdline').exists(), reason='only Linux has /proc')
def test_it_is_found_though_others_end_while_they_are_listed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Whoever looks at the command line of one that ends just then gets this error, which Python's
    own search for files hands on."""
    home = tmp_path / 'a-build/home'

    def ended(path: Path, *args: object, real: Callable[..., object], **named: object) -> object:
        if path.name == 'cmdline' and path.parent.name != str(left):
            raise ProcessLookupError(errno.ESRCH, 'No such process', str(path))
        return real(path, *args, **named)

    with _runs('--output-format', f'{home}/auth.json') as left, monkeypatch.context() as here:
        for look in ('stat', 'read_text'):
            here.setattr(Path, look, partialmethod(ended, real=getattr(Path, look)))
        assert left_cli(home) == left


@pytest.mark.skipif(not Path('/proc/self/cmdline').exists(), reason='only Linux has /proc')
def test_where_the_processes_cannot_be_listed_the_build_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Some sandboxes open every folder but this one."""

    def refused(folder: str) -> None:
        raise PermissionError(errno.EACCES, 'Permission denied', folder)

    with monkeypatch.context() as here:
        here.setattr(os, 'listdir', refused)
        assert left_cli(tmp_path) is None


@pytest.mark.parametrize(
    ('given', 'named'),
    [
        (['--agent', 'claude'], '--agent'),
        (['--headless', '--mode', 'docker'], '--headless, --mode'),
        (['--out', 'elsewhere', '--request', 'Say more.'], '--out, --request'),
        (['--repair', 'a-gym'], '--repair'),
    ],
)
def test_the_rest_stays_as_it_was_asked_for(
    given: list[str], named: str, claude: Claude, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.built()

    assert claude.resumed(*given) == 2

    said = f'--resume goes on with a build as it was asked for: leave out {named}\n'
    assert said in capsys.readouterr().err and len(claude.starts) == 1


@pytest.mark.parametrize(
    ('given', 'said'),
    [
        (['a-folder', '--resume', 'out'], 'leave out the source\n'),
        (['a-folder'], 'Give --agent claude or --agent codex\n'),
        (['--agent', 'claude'], 'Give a source, or a gym with --repair\n'),
    ],
)
def test_a_command_that_says_too_much_or_too_little(
    given: list[str], said: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli('build', *given) == 2

    assert said in capsys.readouterr().err


def test_a_local_build_is_asked_for_its_consent_again(
    claude: Claude, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local = '--unsafe-local-qa'
    claude.built('--mode', 'local', local)
    assert f'deepgym build --resume {claude.out} {local}\n' in capsys.readouterr().err

    assert claude.resumed() == 2 and len(claude.starts) == 1

    assert local in capsys.readouterr().err
    assert claude.resumed(local) == 0
    assert 'Its gym is checked with --mode local.\n' in capsys.readouterr().out
