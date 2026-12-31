"""A build says what it lacks before it starts a CLI, and what the person should know."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.exceptions import DeepGymError
from deepgym.factory import builder_start
from deepgym.factory.builder import build
from deepgym.factory.builder_gate import qa_client
from deepgym.factory.builder_start import (
    NotReadyError,
    check_claude,
    check_ready,
    start_note,
)
from deepgym.qa.mutants import judge_stays_offline
from tests.test_builder_commands import _launch

_E2B = '--mode e2b or --mode modal (cloud sandboxes, each with its SDK and a key)'
_LOCAL = '--mode local --unsafe-local-qa (this machine, as your user)'


@pytest.fixture(autouse=True)
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The gate's client on a Mac where Docker runs. No test starts a sandbox."""
    made = Mock()
    monkeypatch.setattr('sys.platform', 'darwin')
    monkeypatch.setattr(builder_start, 'qa_client', lambda mode: made)
    monkeypatch.setattr(builder_start, 'local_isolation_kind', lambda: 'macos')
    # The classes of E2B and Modal load an SDK, which this machine may not have.
    monkeypatch.setattr(builder_start, 'judge_stays_offline', lambda mode: True)
    return made


_NO_DOCKER = (
    'This build checks its gym with --mode docker, which does not work here: Docker is not '
    'installed, or `docker` is not on your PATH. Get it from '
    'https://docs.docker.com/get-started/get-docker/. Fix that, or start a build that checks it '
    f'elsewhere: {_E2B}, or {_LOCAL}.'
)


def test_a_build_without_docker_says_so_with_the_ways_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder_start, 'qa_client', qa_client)
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(NotReadyError) as stopped:
        check_ready('claude', 'docker')
    assert str(stopped.value) == _NO_DOCKER


@pytest.mark.parametrize('headless', [['--headless'], []])
def test_a_build_that_lacks_something_starts_nothing_and_exits_2(
    headless: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bare_host: Path,
    builds_dir: Path,
) -> None:
    monkeypatch.setattr('deepgym.factory.builder.check_ready', check_ready)
    monkeypatch.setattr(builder_start, 'qa_client', qa_client)
    monkeypatch.setattr('sys.platform', 'darwin')
    launch = Mock()
    monkeypatch.setattr('deepgym.factory.builder_steps.run_cli', launch)
    fake = tmp_path / 'bin' / 'claude'
    fake.parent.mkdir()
    fake.touch(0o755)
    monkeypatch.setenv('PATH', str(fake.parent))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    source, out = tmp_path / 'source.py', tmp_path / 'out'
    source.touch()
    args = ['deepgym', 'build', str(source), '--agent', 'claude', '--out', str(out), *headless]
    monkeypatch.setattr(sys, 'argv', args)

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert capsys.readouterr().err == f'Error: {_NO_DOCKER}\n'
    launch.assert_not_called()
    assert not out.exists() and not builds_dir.exists()


@pytest.mark.usefixtures('bare_host')
@pytest.mark.parametrize(
    ('has_cli', 'said'),
    [
        (False, 'Error: claude is not on PATH. Install and sign in to the CLI first.\n'),
        (True, "Error: DeepGym cannot use the host's Claude Code login: "),
    ],
    ids=['missing', 'signed-out'],
)
def test_a_cli_that_is_missing_or_signed_out_exits_2_too(
    has_cli: bool,
    said: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    if has_cli:
        (tmp_path / 'claude').touch(0o755)
    monkeypatch.setenv('PATH', str(tmp_path))
    source = tmp_path / 'source.py'
    source.touch()
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'build', str(source), '--agent', 'claude'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert capsys.readouterr().err.startswith(said)
    assert not builds_dir.exists()


def test_the_gates_sandbox_is_tried_before_the_session(
    client: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    """A key that is refused shows only once a sandbox is asked for."""
    assert check_ready('claude', 'e2b') == ''
    client.try_provider.assert_called_once()
    assert capsys.readouterr().out == 'Trying e2b, where the gym will be checked.\n'
    assert check_ready('claude', 'docker') == ''  # Its first start takes a while.
    assert capsys.readouterr().out.endswith(' checked. The first time it loads an image.\n')
    client.try_provider.reset_mock()

    client.try_provider.side_effect = DeepGymError('E2B refused the key (E2B_API_KEY): no key.')
    with pytest.raises(NotReadyError) as stopped:
        check_ready('claude', 'e2b')
    assert str(stopped.value) == (
        'This build checks its gym with --mode e2b, which does not work here: E2B refused the key '
        '(E2B_API_KEY): no key. Fix that, or start a build that checks it elsewhere: '
        f'--mode docker, or {_LOCAL}.'
    )


def test_a_missing_sdk_is_named_before_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = Mock(side_effect=DeepGymError("mode='modal' needs its SDK: pip install x"))
    monkeypatch.setattr(builder_start, 'qa_client', broken)
    with pytest.raises(NotReadyError, match='needs its SDK: pip install x. Fix that, or'):
        check_ready('codex', 'modal')


def test_local_mode_starts_no_sandbox_but_needs_one_that_works(
    client: Mock, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check_ready('claude', 'local') == ''
    client.try_provider.assert_not_called()
    assert capsys.readouterr().out == ''
    monkeypatch.setattr(builder_start, 'local_isolation_kind', lambda: 'none')
    monkeypatch.setattr(builder_start, 'bwrap_help', lambda: 'Install it')
    with pytest.raises(NotReadyError, match=r'none works here\. Install it, or') as stopped:
        check_ready('codex', 'local')
    assert str(stopped.value).endswith(
        f'or start a build that checks it elsewhere: --mode docker, or {_E2B}.'
    )


@pytest.mark.parametrize('mode', ['apple', 'daytona', 'docker', 'local'])
def test_a_mode_that_can_pass_no_gym_with_code_is_said_so(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(builder_start, 'judge_stays_offline', judge_stays_offline)
    said = (
        f'With --mode {mode} only a multi-turn gym that writes data files gets a verdict: the gate '
        'cannot try broken versions of any other answer there.'
    )
    assert check_ready('claude', mode) == (said if mode in ('apple', 'daytona') else '')


def test_what_a_mode_cannot_decide_reaches_the_person_and_the_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bare_host: Path,
    builds_dir: Path,
) -> None:
    monkeypatch.setattr(
        'deepgym.factory.builder.check_ready', lambda agent, mode, image: 'Only data.'
    )
    source = tmp_path / 'source.py'
    source.touch()
    prompt = _launch('claude', str(source), tmp_path, monkeypatch, headless=True)[-1]
    assert prompt.endswith(' Only data.')  # It is not told to stop.
    advice = 'For any other gym, stop here and use --mode docker, e2b or modal.'
    advice = f'Only data. {advice}\nClaude Code '
    assert capsys.readouterr().out.startswith(advice)


@pytest.mark.usefixtures('bare_host')
@pytest.mark.parametrize('pressed', ['enter', 'ctrl-c'])
def test_nothing_starts_before_the_person_at_the_terminal_has_read_the_note(
    pressed: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    builds_dir: Path,
) -> None:
    """Claude Code's first screen pushes the note away. Ctrl-C leaves no folder behind, so the
    same command works again."""
    shown = []

    def read_key() -> str:
        shown.append(capsys.readouterr())
        assert not (tmp_path / 'output').exists() and not builds_dir.exists()
        if pressed == 'ctrl-c':
            raise KeyboardInterrupt
        return '\n'

    monkeypatch.setattr(sys, 'stdin', Mock(isatty=lambda: True, readline=read_key))
    source = tmp_path / 'source.py'
    source.touch()
    if pressed == 'enter':
        _launch('claude', str(source), tmp_path, monkeypatch, headless=False, mode='local')
    else:
        with pytest.raises(KeyboardInterrupt):
            _launch('claude', str(source), tmp_path, monkeypatch, headless=False, mode='local')
        assert not (tmp_path / 'output').exists() and not builds_dir.exists()
    ((out, err),) = shown
    assert out.endswith(
        'Press Enter to start it. Ctrl-C stops the build; with --headless it needs nobody.\n'
    )
    assert err.startswith(
        'WARNING: with --unsafe-local-qa, what the agent writes (the grader, and '
    )


@pytest.mark.usefixtures('bare_host', 'builds_dir')
@pytest.mark.parametrize(
    ('out', 'said'), [('output', 'Cannot create --out '), ('code/output', '--out must be outside')]
)
def test_an_out_that_cannot_be_is_said_before_the_person_presses_enter(
    out: str, said: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdin = Mock(isatty=lambda: True)
    monkeypatch.setattr(sys, 'stdin', stdin)
    (tmp_path / 'output').mkdir()
    (tmp_path / 'code').mkdir()
    (tmp_path / 'claude').touch(0o755)
    monkeypatch.setenv('PATH', str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    with pytest.raises(ValueError, match=said):
        build(str(tmp_path / 'code'), 'claude', tmp_path / out, headless=False, mode='docker')
    stdin.readline.assert_not_called()


@pytest.mark.usefixtures('bare_host', 'builds_dir')
@pytest.mark.parametrize(('terminal', 'headless'), [(True, True), (False, False)])
def test_a_build_with_nobody_at_a_terminal_waits_for_no_key(
    terminal: bool, headless: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdin = Mock(isatty=lambda: terminal)
    monkeypatch.setattr(sys, 'stdin', stdin)
    source = tmp_path / 'source.py'
    source.touch()
    _launch('claude', str(source), tmp_path, monkeypatch, headless=headless)
    stdin.readline.assert_not_called()


@pytest.mark.parametrize(
    ('installed', 'kind', 'said'),
    [
        (
            (),
            'none',
            "Claude Code's sandbox needs bubblewrap and socat on Linux. Install them first, with "
            'sudo apt update && sudo apt install bubblewrap socat on Debian or Ubuntu.',
        ),
        (
            ('bwrap',),
            'bwrap',
            "Claude Code's sandbox needs socat on Linux. Install it first, with sudo apt update "
            '&& sudo apt install socat on Debian or Ubuntu.',
        ),
        (('bwrap', 'socat'), 'none', 'Claude Code cannot confine its commands here. AppArmor.'),
        (('bwrap', 'socat'), 'bwrap', None),
    ],
)
def test_claude_code_on_linux_needs_the_programs_of_its_own_sandbox(
    installed: tuple[str, ...], kind: str, said: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched = []

    def which(program: str, path: str) -> str | None:
        searched.append(path)
        return f'/usr/bin/{program}' if program in installed else None

    monkeypatch.setattr('sys.platform', 'linux')
    monkeypatch.setattr(builder_start.shutil, 'which', which)
    monkeypatch.setattr(builder_start, 'bwrap_help', lambda: 'AppArmor')
    monkeypatch.setattr(builder_start, 'local_isolation_kind', lambda: kind)
    if said is None:
        assert check_ready('claude', 'docker') == ''
    else:
        with pytest.raises(NotReadyError) as stopped:
            check_ready('claude', 'docker')
        assert str(stopped.value) == said
    # A build's PATH holds the system's folders alone, so a copy elsewhere does not count.
    assert set(searched) == {'/usr/bin:/bin:/usr/sbin:/sbin'}
    searched.clear()
    assert check_ready('codex', 'docker') == '' and not searched  # Codex brings its own sandbox.


@pytest.mark.parametrize(
    ('banner', 'fits'),
    [
        ('2.1.352 (Claude Code)', True),
        ('2.2.0 (Claude Code)', True),
        ('2.1.351 (Claude Code)', False),
        ('1.0.128 (Claude Code)', False),
        ('3.0.0 (Claude Code)', False),
        ('', False),
    ],
)
def test_a_build_needs_a_claude_code_whose_sandbox_was_tried(banner: str, fits: bool) -> None:
    """An older one may not know the settings that hold the commands and hide the login."""
    if fits:
        check_claude(banner)
        return
    with pytest.raises(NotReadyError) as stopped:
        check_claude(banner)
    assert str(stopped.value).startswith('DeepGym needs Claude Code 2.1.352 or a later 2.x, which')
    assert str(stopped.value).endswith('Update it with claude update.')


@pytest.mark.parametrize(
    ('agent', 'headless', 'asked'), [('claude', False, 1), ('claude', True, 1), ('codex', True, 0)]
)
def test_every_build_with_claude_code_asks_for_its_version(
    agent: str,
    headless: bool,
    asked: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bare_host: Path,
    builds_dir: Path,
) -> None:
    check = Mock()
    monkeypatch.setattr('deepgym.factory.host_cli.check_claude', check)
    source = tmp_path / 'source.py'
    source.touch()
    _launch(agent, str(source), tmp_path, monkeypatch, headless=headless)
    assert check.call_count == asked


def test_a_terminal_build_says_how_long_what_runs_unasked_and_when_the_gate_starts() -> None:
    note = start_note('claude', '/code/repo', headless=False, limits='')
    assert note.splitlines() == [
        'Claude Code opens now and writes the gym. Builds with Claude Code took us 8 to 76 '
        'minutes, most of them under half an hour.',
        'First it asks for a color theme, whether to use your API key if you have set one, and '
        'whether you trust the folder. Choose Yes for the key and the folder: No is marked both '
        'times. Its security notes in between wait for Enter.',
        'After that the top of its screen names the model, and it runs commands without asking. '
        "They can read only the build's workspace, your source and the programs they run on, write "
        'only in the workspace and reach no network.',
        'When it says that it is done, type /exit. The gym is checked after that, not before.',
        'Press Enter to start it. Ctrl-C stops the build; with --headless it needs nobody.',
    ]
    web = start_note('claude', 'https://github.com/o/r', headless=False, limits='')
    assert 'write only in the workspace and reach only github.com.' in web


def test_a_headless_build_says_how_long_and_where_to_watch() -> None:
    note = start_note('codex', '/code/repo', headless=True, limits='')
    assert note == (
        'Codex writes the gym now, on its own, with its default model. Builds with Claude Code '
        'took us 8 to 76 minutes, most of them under half an hour. To watch it, run deepgym '
        'console in another terminal.'
    )
