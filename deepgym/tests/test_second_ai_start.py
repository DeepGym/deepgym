"""When ``deepgym qa ENV --second-ai claude`` starts no session, and what it says before one."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli_second_ai import _why_not
from deepgym.factory import builder_system, second_ai, second_ai_probe
from deepgym.factory.builder_credentials import HostCredential
from deepgym.factory.builder_start import NotReadyError
from deepgym.factory.scaffold import scaffold
from deepgym.qa.report import Outage, QAReport
from tests import second_ai_stand_in, test_builder
from tests.second_ai_stand_in import StandIn, qa
from tests.test_answer_inputs import gym as gym_fixture  # noqa: F401
from tests.test_builder_reads import claude_reads

pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.
claude, gym = second_ai_stand_in.claude, second_ai_stand_in.gym  # Bound here for pytest.


def test_none_is_started_where_it_could_read_the_verifier(
    gym: Path,
    claude: StandIn,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    looked = Mock(side_effect=NotReadyError('It would not be blind here.'))
    monkeypatch.setattr(second_ai, 'check_blind', looked)

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    assert code == 2 and said.endswith('\nError: It would not be blind here.\n')
    assert looked.call_args.args[1] == gym and 'Claude Code writes now' not in said
    assert not claude.ran() and not (tmp_path / 'reports').exists()


def test_without_claude_code_the_command_says_so_and_exits_2(
    gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit code 1 is that of a gym that failed."""
    which = shutil.which
    monkeypatch.setattr(
        shutil, 'which', lambda name, **more: None if name == 'claude' else which(name, **more)
    )

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    missing = 'claude is not on PATH. Install and sign in to the CLI first.'
    assert code == 2 and said.endswith(f'\nError: {missing}\n')


@pytest.mark.parametrize(
    ('got', 'ways'),
    [
        (['the list of its files', 'a search in its files'], [second_ai_probe._MOVE]),
        (["QA's reports"], ['Set DEEPGYM_QA_DIR to a folder in your home.']),
        (
            ['the list of its files', 'the deepgym package'],
            [
                second_ai_probe._MOVE,
                'Install DeepGym into a virtual environment in your home.',
            ],
        ),
    ],
)
def test_the_way_out_fits_what_stands_open(
    gym: Path, monkeypatch: pytest.MonkeyPatch, got: list[str], ways: list[str]
) -> None:
    monkeypatch.setattr(second_ai_probe, '_refused', lambda _, tries: tries.keys() - {*got})

    with pytest.raises(NotReadyError) as stopped:
        second_ai_probe.check_blind(Mock(), gym)

    assert str(stopped.value).endswith(f' {", ".join(got)}. {" ".join(ways)}')


def test_a_claude_code_that_does_not_get_through_is_no_proof(
    gym: Path, claude: StandIn, tmp_path: Path
) -> None:
    """Nothing was refused there, as nothing was tried. And nobody gets the login for a try."""
    work, home = tmp_path / 'session/work', tmp_path / 'session/home'
    work.mkdir(parents=True)
    home.mkdir()
    login = HostCredential({'ANTHROPIC_API_KEY': 'my-own-key'}, {}, frozenset())
    session = second_ai.BlindSession(str(claude.program), login, work, home)

    with pytest.raises(NotReadyError, match='in its folder. It says: FileNotFoundError: '):
        second_ai_probe.check_blind(session, gym)

    _, env, _ = claude.saw()
    assert env['ANTHROPIC_API_KEY'] == 'no-key' and 'my-own-key' not in json.dumps(env)
    assert env['ANTHROPIC_BASE_URL'].startswith('http://127.0.0.1:')


@pytest.mark.parametrize('system', [False, True], ids=['in that of Python', 'in a system folder'])
def test_no_folder_of_builds_is_open_to_it(
    system: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also where a folder that it reads holds them."""
    if system:
        monkeypatch.setattr(builder_system, '_LINUX', (str(tmp_path),))
    else:
        monkeypatch.setattr(second_ai, 'readable_paths', lambda *_: (tmp_path,))
    work, home = tmp_path / 'session/work', tmp_path / 'session/home'
    work.mkdir(parents=True)
    home.mkdir()
    login = HostCredential({}, {}, frozenset())
    session = second_ai.BlindSession('claude', login, work, home)
    with session.locked(login) as (argv, _):
        denied = claude_reads(argv)['denyRead']
    assert {str(tmp_path / 'builds'), str(tmp_path / '.deepgym/builds')} <= {*denied}


def test_another_model_goes_by_its_full_name(
    gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    code, said = qa(gym, capsys, '--second-ai', 'sonnet')
    assert code == 2 and "'sonnet' is neither claude nor the full name of a model such as " in said
    assert not claude.ran()

    _, said = qa(gym, capsys, '--second-ai', 'claude-sonnet-5-6')
    argv, _, _ = claude.saw()
    assert argv[argv.index('--model') + 1] == 'claude-sonnet-5-6'
    assert '\nModel: claude-test.\n' in said


def test_none_is_started_where_it_is_of_no_use(
    gym: Path, claude: StandIn, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    function = scaffold('cents', 'function', tmp_path)
    code, said = qa(function, capsys, '--second-ai', 'claude')
    assert (
        code == 2 and 'cents takes no patches. A second AI writes these, and scripts for a ' in said
    )

    (gym / 'verifier.py').write_text('return 0.0\n')
    code, said = qa(gym, capsys, '--second-ai', 'claude')
    assert code == 1
    assert 'No second AI was started: QA fails without one (reference_passes' in said
    outage = Outage(at=datetime.now(timezone.utc), why='No Docker')
    nowhere = QAReport(environment='halves', checks=[], outage=outage)
    assert _why_not(nowhere) == 'QA cannot run here: No Docker'
    assert not claude.ran()


def test_a_driver_of_the_verifier_under_repo_is_named(
    gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    """Not so what the fix changes (core.py), what the code imports and what the task shows."""
    code = {'driver': 'print(4)\n', 'util': 'X = 1\n', 'shown': 'Y = 1\n', 'mute': 'Z = 1\n'}
    for name, text in code.items():
        (gym / f'repo/tool/{name}.py').write_text(text)
    with (gym / 'repo/tool/core.py').open('a') as core:
        core.write('\n\ndef other():\n    from tool.util import X\n    return X\n')
    with (gym / 'task.md').open('a') as task:
        task.write('This is `shown.py`:\n\nY = 1\n')
    verifier = gym / 'verifier.py'
    verifier.write_text(f'# core.py driver.py util.py shown.py\n{verifier.read_text()}')

    _, said = qa(gym, capsys, '--second-ai', 'claude')

    own = 'The verifier itself uses this, and the second AI can read it: repo/tool/driver.py. '
    assert own in said
    knew = '\nIt could read repo/tool/driver.py, so it knew part of the grader. If that shows '
    then = 'how answers are graded, move it beside repo/ before you ask again.\n\nRead first what'
    assert f'{knew}{then}' in said


def test_a_fix_of_files_that_are_not_under_repo_is_refused(
    gym: Path, claude: StandIn, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nobody but its author could tell which of them a solver may see."""
    (gym / 'repo').rename(gym / 'code')
    metadata = (gym / 'metadata.json').read_text()
    (gym / 'metadata.json').write_text(metadata.replace('"repo"', '"code"'))

    code, said = qa(gym, capsys, '--second-ai', 'claude')

    assert code == 2
    assert 'gets the files under repo/ and no other, and the fix of halves needs more' in said
    assert not claude.ran()
