"""Where ``deepgym run``, ``run-batch`` and ``eval`` run a grader, and what ``run``, ``check`` and
``qa`` say before one runs on this machine."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.cli import _build_parser, main
from deepgym.factory.scaffold import scaffold
from deepgym.models import RunResult
from deepgym.qa.report import QACheck, QAReport
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256
from tests.build_records import a_build, a_report
from tests.test_harbor_task_config import task_folder
from tests.test_sandbox_images import _recorded_opens

_COMMANDS = {
    'run': ['run', 'cents', '--solution', 'an answer'],
    'run-batch': ['run-batch', '--task', 't', '--verifier', 'return 1.0', '--solutions-dir', '.'],
    'eval': ['eval', '--suite', 'coding', '--solutions-dir', '.'],
    'check': ['check', 'cents'],
    'qa': ['qa', 'cents'],
}
_VERIFIER = 'def verify(solution_path):\n    return 1.0  # as an agent wrote it\n'
_FULL_MARKS = RunResult(
    score=1.0,
    passed=True,
    output='',
    stderr='',
    exit_code=0,
    execution_time_ms=1.0,
    sandbox_id='local',
)


def _deepgym(monkeypatch: pytest.MonkeyPatch, *args: str) -> int | str | None:
    """Run ``deepgym`` with *args* and return its exit code."""
    monkeypatch.setattr(sys, 'argv', ['deepgym', *args])
    try:
        main()
    except SystemExit as ended:
        return ended.code
    return 0


def _warnings(printed: str) -> list[str]:
    return [line for line in printed.splitlines() if 'WARNING' in line]


@pytest.fixture()
def graded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every answer gets full marks, and no grader runs."""
    monkeypatch.setattr(DeepGym, 'run', lambda self, env, answer: _FULL_MARKS)


@pytest.fixture()
def checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``deepgym check`` and ``deepgym qa`` find nothing wrong, and no grader runs. The reports of
    ``qa`` stay in the test's own folder."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    names = ('reference_passes', 'protocol', 'approval')
    fine = [QACheck(name=name, status='pass', details='it holds') for name in names]
    for module in ('deepgym.factory.check', 'deepgym.cli_sets'):
        monkeypatch.setattr(f'{module}.check_env', lambda folder, dg: fine)
    report = 'deepgym.qa.run_qa'
    monkeypatch.setattr(report, lambda gym, dg, options: QAReport.from_run(str(gym), fine))


@pytest.fixture()
def built(tmp_path: Path) -> Path:
    """A gym that a build delivered, with the record of that build and of two others."""
    workspace, delivered = tmp_path / 'deepgym-build-1', tmp_path / 'deepgym-build-1-gym-x'
    for envs in (workspace / 'envs', delivered / 'envs'):
        envs.mkdir(parents=True)
        gym = scaffold('cents', 'function', envs)
        (gym / 'verifier.py').write_text(_VERIFIER, encoding='utf-8')
    a_build(ValueError('the agent left no gym'))
    a_build(
        a_report('pass'),
        workspace=str(workspace),
        gym='cents',
        gym_path=str(gym),
        environment_sha256=environment_sha256(load_environment_dir(gym)),
    )
    a_build(a_report('pass'), gym='gone', gym_path=str(tmp_path / 'gone'))
    return gym


def test_every_command_takes_the_same_modes() -> None:
    parse = _build_parser().parse_args
    given_none = {name: parse(args).mode for name, args in _COMMANDS.items()}
    assert given_none == dict.fromkeys(('run', 'run-batch', 'eval'), 'auto') | {
        'check': 'local',
        'qa': 'local',
    }
    for args in _COMMANDS.values():
        modes = ['local', 'daytona', 'auto', 'docker', 'e2b']
        assert [parse([*args, '--mode', mode]).mode for mode in modes] == modes
        with pytest.raises(SystemExit):
            parse([*args, '--mode', 'elsewhere'])


@pytest.mark.parametrize('command', ['run', 'run-batch', 'eval'])
def test_the_grader_runs_in_the_sandbox_that_mode_names(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    opened = _recorded_opens(monkeypatch)
    monkeypatch.chdir(tmp_path)
    gym = scaffold('cents', 'function', tmp_path)
    metadata = json.loads((gym / 'metadata.json').read_text(encoding='utf-8'))
    (gym / 'metadata.json').write_text(json.dumps(metadata | {'image': 'my-packages'}))
    Path('reverse_string.py').write_text('def reverse_string(s):\n    return s[::-1]\n')

    assert _deepgym(monkeypatch, *_COMMANDS[command], '--mode', 'docker') == 0
    assert opened == [('docker', 'my-packages' if command == 'run' else None)]
    assert 'WARNING' not in capsys.readouterr().err


@pytest.mark.usefixtures('graded', 'registry_cache')
@pytest.mark.parametrize('mode', [[], ['--mode', 'local'], ['--json']])
@pytest.mark.parametrize(
    'place', ['there', 'registered', 'a copy', 'moved', 'gone', 'changed since']
)
def test_an_agents_grader_on_this_machine_is_announced(
    place: str,
    mode: list[str],
    built: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    gym = str(built)
    if place == 'registered':
        assert _deepgym(monkeypatch, 'register', gym, '--as', 'mine') == 0
        gym = 'mine/cents'
    elif place == 'a copy':
        shutil.rmtree(tmp_path / 'deepgym-build-1')
        gym = shutil.copytree(built, tmp_path / 'my_gym')
        (gym / 'task.md').write_text('The same task, in other words.\n', encoding='utf-8')
    elif place == 'moved':
        gym = shutil.move(built, tmp_path / 'my_gym')
        (gym / 'task.md').write_text('The same task, in other words.\n', encoding='utf-8')
    elif place == 'gone':  # Moved, and the folders of the build are deleted.
        gym = shutil.move(built, tmp_path / 'my_gym')
        shutil.rmtree(tmp_path / 'deepgym-build-1')
    elif place == 'changed since':
        (built / 'verifier.py').write_text(f'{_VERIFIER}# and a person after it\n')
    capsys.readouterr()

    assert _deepgym(monkeypatch, 'run', str(gym), '--solution', 'x', '--timeout', '9', *mode) == 0
    out, err = capsys.readouterr()
    (line,) = _warnings(err)
    assert 'an agent wrote' in line and 'on this machine as your user' in line
    assert '--mode docker' in line and 'WARNING' not in out
    if '--json' in mode:
        assert json.loads(out)['score'] == 1.0


@pytest.mark.usefixtures('graded')
def test_no_word_of_it_where_no_agent_wrote_the_grader_or_it_runs_elsewhere(
    built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def said(*args: str) -> bool:
        _deepgym(monkeypatch, 'run', *args, '--solution', 'x')
        return 'WARNING' in capsys.readouterr().err

    own = scaffold('own_cents', 'function', tmp_path)
    harbor = task_folder(tmp_path / 'task', '[environment]\ndocker_image = "agent"\n')
    task, verifier = str(built / 'task.md'), str(built / 'verifier.py')

    assert not said(str(own)) and not said('reverse_string') and not said(str(harbor))
    assert not said('--task', task, '--verifier', verifier)
    assert said(str(built))
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    assert not said(str(built), '--mode', 'docker')
    monkeypatch.setattr(DeepGym, '_init_daytona', staticmethod(lambda key, url: object()))
    monkeypatch.setenv('DAYTONA_API_KEY', 'a made-up key')
    assert not said(str(built)) and said(str(built), '--mode', 'local')


def test_a_gym_that_takes_no_single_answer_runs_no_grader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    gym = scaffold('ledger', 'multi-turn', tmp_path)
    a_build(a_report('pass'), gym_path=str(gym))
    assert _deepgym(monkeypatch, 'run', str(gym), '--solution', 'x') == 2
    out, err = capsys.readouterr()
    assert 'Multi-turn environments need an agent' in out and 'WARNING' not in err


@pytest.mark.usefixtures('checked')
@pytest.mark.parametrize('command', [['check'], ['qa'], ['qa', '--json']], ids=' '.join)
def test_check_and_qa_announce_it_too(
    command: list[str],
    built: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    assert _deepgym(monkeypatch, *command, str(built)) == 0
    out, err = capsys.readouterr()
    (line,) = _warnings(err)
    assert line.startswith("WARNING: an agent wrote this gym's grader") and not _warnings(out)
    if '--json' in command:
        assert json.loads(out)[0]['status'] == 'pass'


@pytest.mark.usefixtures('checked', 'registry_cache')
@pytest.mark.parametrize('command', ['check', 'qa'])
def test_for_several_gyms_it_is_one_line_that_names_them(
    command: str,
    built: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    copy = shutil.copytree(built, tmp_path / 'copy')
    names = ('own', 'broken', 'deleted')
    own, broken, deleted = (scaffold(name, 'function', tmp_path) for name in names)
    gyms = map(str, (built, copy, own, broken, deleted))
    assert _deepgym(monkeypatch, 'register', *gyms, '--as', 'mine') == 0
    (broken / 'metadata.json').write_text('{', encoding='utf-8')
    shutil.rmtree(deleted)
    capsys.readouterr()

    _deepgym(monkeypatch, command, 'mine')
    out, err = capsys.readouterr()
    (line,) = _warnings(err)
    assert 'of 2 of these 5 gyms (mine/cents, mine/copy)' in line and not _warnings(out)

    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    _deepgym(monkeypatch, command, 'mine', '--mode', 'docker')
    _deepgym(monkeypatch, command, str(own))
    assert not _warnings(capsys.readouterr().err)


@pytest.mark.usefixtures('graded', 'checked')
@pytest.mark.parametrize('command', ['run', 'check', 'qa'])
def test_answers_that_macos_has_no_sandbox_for_are_announced(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Before the run, which gives them no verdict. What only a comment says does not count."""

    def warnings(gym: Path, *mode: str) -> list[str]:
        answer = ['--solution', 'x'] if command == 'run' else []
        _deepgym(monkeypatch, command, str(gym), *answer, *mode)
        return _warnings(capsys.readouterr().err)

    alone, starting = (scaffold(name, 'script', tmp_path) for name in ('alone', 'starting'))
    refused = 'allow_subprocess=False,  # not allow_subprocess=True'
    for gym, given in ((alone, refused), (starting, 'allow_subprocess=True,')):
        verifier = (gym / 'verifier.py').read_text(encoding='utf-8')
        assert verifier.count('input=stdin') == 1
        verifier = verifier.replace('input=stdin', f'{given}\n            input=stdin')
        (gym / 'verifier.py').write_text(verifier, encoding='utf-8')
    monkeypatch.setattr('deepgym.cli_mode.local_isolation_kind', lambda: 'macos')
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)

    (line,) = warnings(starting)
    assert line.startswith("WARNING: this gym's answers start other programs")
    assert 'on a Mac they get no verdict' in line and 'Use --mode docker, e2b or modal' in line
    assert warnings(alone) == warnings(starting, '--mode', 'docker') == []
    monkeypatch.setattr('deepgym.cli_mode.local_isolation_kind', lambda: 'bwrap')
    assert warnings(starting) == []
