"""``deepgym build --resume``: a build that ended without a gym goes on in its workspace."""

import json
import shlex
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.console.episode_store import read_held_traces
from deepgym.factory import builder_start
from deepgym.factory.build_store import build_file, read_events
from deepgym.factory.source_files import SOURCE_CHECK, source_check
from deepgym.qa.report import QAReport
from tests import resume_stand_in, source_repo, test_builder
from tests.build_records import a_report
from tests.resume_stand_in import (
    Claude,
    Ending,
    at_a_limit,
    crashed,
    gives_up,
    refused,
    stopped,
)
from tests.source_repo import commit, git
from tests.test_builder_renewal import REFUSAL, keep_login, kinds

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude, gate = resume_stand_in.claude, resume_stand_in.gate
fixed_project = source_repo.fixed_project
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_STOPPED = 'The build was stopped, and it goes on from here.'
_RENEWED = "Claude Code's login was renewed on this machine. The build goes on with the new one."


@pytest.mark.parametrize(
    ('ends', 'code'),
    [(stopped, 130), (refused, 2), (at_a_limit, 2), (crashed, 2), (gives_up, 2)],
)
def test_a_build_goes_on_in_its_session(
    ends: Callable[[Path], Ending], code: int, claude: Claude, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.works[0] = ends
    git(claude.source, 'init', '-q')
    commit(claude.source, {}, 'All of it')

    assert claude.built() == code

    assert f'deepgym build --resume {claude.out}\n' in capsys.readouterr().err
    before = claude.record()

    assert claude.resumed() == 0

    # The same options but for its settings, which name a new folder for temporary files.
    begun, again = ([option for option in run if option[:1] != '{'] for run in claude.starts)
    assert again[:-1] == [*begun[:-2], '--resume', 'its-session', '--']
    assert again[-1].startswith('This build was stopped, and it goes on now in the same workspace.')
    assert 'The source has changed' not in again[-1]
    record = claude.record()
    assert (record.id, record.started_at) == (before.id, before.started_at)
    assert (record.status, record.exit_code, record.error) == ('gate_passed', 0, None)
    said = capsys.readouterr().out
    assert said.startswith(
        f'Going on with the build from {claude.source}. Its gym is checked with --mode docker.\n'
    )
    assert 'The source has changed' not in said


def test_the_command_names_the_folder_of_all_builds_if_that_was_given(
    claude: Claude, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It may have been given for the first command alone."""
    given = claude.builds.with_name('all builds')
    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(given))
    claude.built()

    command = f"DEEPGYM_BUILDS_DIR='{given}' deepgym build --resume {claude.out}\n"
    assert f'To go on with this build later: {command}' in capsys.readouterr().err
    assert claude.resumed() == 0

    monkeypatch.setenv('DEEPGYM_BUILDS_DIR', str(claude.builds))
    assert claude.resumed() == 2
    said = f'No build has worked in {claude.out}, as far as {claude.builds} says. '
    assert said in capsys.readouterr().err


def test_the_record_and_the_trace_hold_all_parts(claude: Claude) -> None:
    claude.works = [stopped, gives_up, claude.leaves_a_gym]

    assert [claude.built(), claude.resumed(), claude.resumed()] == [130, 2, 0]

    session = read_events(claude.builds, claude.record().id)
    first, second, third = (['init', f'Run {n}.'] for n in (1, 2, 3))
    shown = [kind for kind in map(_kind, session) if kind != 'a result']
    assert shown == [*first, _STOPPED, *second, 'success', _STOPPED, *third, 'success']
    traces = read_held_traces(claude.out.parent / 'console.db').traces
    # Ctrl-C leaves no trace. The one of the last part holds them all, under the first prompt.
    (trace,) = (trace for trace in traces if trace.trace_id == claude.record().trace_id)
    (step,) = trace.steps
    assert list(step.action.events) == session and len(traces) == 2
    assert trace.task == claude.starts[0][-1] and trace.error is None
    assert step.action.content == shlex.join(claude.starts[2])


def _kind(event: dict) -> str:
    return 'a result' if event.get('type') == 'user' else kinds([event])[0]


def test_a_build_that_was_killed_goes_on(claude: Claude) -> None:
    """Its record says that it runs, and the last line of its session is not whole."""
    claude.works.insert(1, stopped)
    claude.built()
    record = claude.killed()
    events = build_file(claude.builds, record.id, '.jsonl')
    with events.open('a') as session:
        session.write('{"type":"assist')

    assert record.status == 'running' and claude.resumed() == 130

    # After Ctrl-C the session is as it was written, line by line.
    kept = [json.loads(line) for line in events.read_text().splitlines()]
    assert [event['stdout'] for event in kept if 'stdout' in event] == [_STOPPED]
    assert claude.resumed() == 0 and claude.record().status == 'gate_passed'


def test_what_was_changed_by_hand_is_kept_and_checked(claude: Claude, gate: Mock) -> None:
    def leaves_a_part(workspace: Path) -> Ending:
        claude.leaves_a_gym(workspace)
        return stopped(workspace)

    checked = []
    gate.side_effect = lambda gym, *_, **__: checked.append(gym / 'task.md') or a_report('pass')
    claude.works = [leaves_a_part, gives_up]
    claude.built()
    (claude.out / 'envs/pass_at_k/task.md').write_text('My own words.')

    assert claude.resumed() == 0

    assert [task.read_text() for task in checked] == ['My own words.']


def test_the_folder_for_its_gym_is_made_again(claude: Claude) -> None:
    """Whoever wants the agent to write the gym afresh may have removed all of it."""
    claude.built()
    (claude.out / 'envs').rmdir()

    assert claude.resumed() == 0 and claude.record().status == 'gate_passed'


@pytest.mark.parametrize('login', ['key', 'stored'])
def test_it_signs_in_anew(login: str, claude: Claude, monkeypatch: pytest.MonkeyPatch) -> None:
    """The login that a build goes on with can be renewed while it runs, as at a first start."""
    if login == 'stored':
        monkeypatch.delenv('ANTHROPIC_API_KEY')
        keep_login(claude.out.parent, 'the-second-login')

    def is_refused(workspace: Path) -> Ending:
        keep_login(claude.out.parent, 'the-third-login')
        return 1, REFUSAL

    claude.works = [stopped, is_refused, claude.leaves_a_gym]
    claude.built()

    assert claude.resumed() == (0 if login == 'stored' else 2)

    notes = [
        event['stdout']
        for event in read_events(claude.builds, claude.record().id)
        if 'stdout' in event
    ]
    assert notes == ([_STOPPED, _RENEWED] if login == 'stored' else [_STOPPED])


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """The gate's client where Docker runs, asked for real. No test starts a container."""
    made = Mock()
    made.run.return_value = Mock(has_verdict=True)
    monkeypatch.setattr(builder_start, 'qa_client', lambda mode: made)
    monkeypatch.setattr(builder_start, 'check_claude_sandbox', lambda: None)
    monkeypatch.setattr('deepgym.factory.builder_resume.check_ready', builder_start.check_ready)
    return made


@pytest.mark.parametrize(
    ('first', 'now', 'said'),
    [
        ('old', 'new', ' and --image new in place of old.\n'),
        (None, 'new', ' and --image new in place of the default image.\n'),
        ('old', None, ' and --image old.\n'),
        ('old', 'old', ' and --image old.\n'),
        (None, None, '.\n'),
    ],
)
def test_the_first_line_names_the_image_and_the_one_before(
    first: str | None,
    now: str | None,
    said: str,
    claude: Claude,
    client: Mock,
    gate: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude.built(*(['--image', first] if first else []))
    capsys.readouterr()

    assert claude.resumed(*(['--image', now] if now else [])) == 0

    line, _, rest = capsys.readouterr().out.partition('\n')
    assert f'{line}\n'.endswith(f'Its gym is checked with --mode docker{said}')
    used = now or first
    assert (f'Trying the image {used}.\nClaude Code goes on now' in rest) == bool(used)
    assert gate.call_args.kwargs['image'] == used == claude.record().image
    metadata = json.loads(Path(claude.record().gym_path or '', 'metadata.json').read_text())
    assert metadata.get('image') == used


def test_an_image_that_does_not_work_leaves_the_build_as_it_was(
    claude: Claude, client: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.built('--image', 'old')
    before = claude.record()
    client.run.return_value = Mock(has_verdict=False, output='no python3 in it')

    assert claude.resumed('--image', 'new') == 2

    assert 'in the image new: no python3 in it' in capsys.readouterr().err
    assert claude.record() == before and len(claude.starts) == 1

    client.run.return_value = Mock(has_verdict=True)
    assert claude.resumed('--image', 'new') == 0


def test_a_gym_is_compared_with_the_source_as_it_was(
    claude: Claude,
    gate: Mock,
    fixed_project: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The source has moved on by two commits when the build goes on."""
    claude.source, was = fixed_project, git(fixed_project, 'rev-parse', 'HEAD')

    def copies_a_file(workspace: Path) -> Ending:
        copy = workspace / 'envs/due/repo/pay/plan.py'
        copy.parent.mkdir(parents=True)
        copy.write_bytes((fixed_project / 'pay/plan.py').read_bytes())
        (workspace / 'envs/due/task.md').write_text('Correct the due dates.')
        (workspace / 'SOURCE.md').write_text(f'The fix: {was}')
        return stopped(workspace)

    def compares(gym: Path, mode: str, note: Path, **given: object) -> QAReport:
        report = a_report('pass')
        return report.model_copy(
            update={'checks': [*report.checks, source_check(given['repo'], gym, note)]}
        )

    claude.works, gate.side_effect = [copies_a_file, gives_up], compares
    claude.built()
    for number in (1, 2):
        commit(fixed_project, {'pay/plan.py': b'# Written anew.\n' * number}, 'More')

    assert claude.resumed() == 0

    since = f'The source has changed since: it was at commit {was[:12]} when this build began.'
    assert since in capsys.readouterr().out
    assert f' it was at commit {was} when this build began, and HEAD is' in claude.starts[1][-1]
    report = claude.record().report
    (found,) = (check for check in report.checks if check.name == SOURCE_CHECK) if report else ()
    assert found.details.startswith(f'1 of 1 files under repo/ are those of commit {was[:12]}')
