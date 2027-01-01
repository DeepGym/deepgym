"""The last check of a build: what the agent's own check of the same files has shown, that does not
run again, and everything else does."""

from __future__ import annotations

import json
import shutil
from functools import partial
from pathlib import Path

import pytest

from deepgym.factory.builder_gate import gate_build
from deepgym.qa import QAReport
from deepgym.qa.report import read_report, report_path
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256
from tests import checks_stand_in, test_builder
from tests.build_records import a_report
from tests.checks_stand_in import DOWN, GYM, QA, Step, asks, asks_in_vain, takes, writes
from tests.resume_stand_in import Claude, gives_up, stopped

source = test_builder.source  # The same fixtures, bound here so pytest finds them by name.
claude_fixture, gate = checks_stand_in.claude_fixture, checks_stand_in.gate
claude, qa = checks_stand_in.claude, checks_stand_in.qa
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

_NOW = '\nDeepGym checks it now, with --mode {}. That can take many minutes.\n'


def _names_an_image(workspace: Path) -> None:
    metadata = workspace / GYM / 'metadata.json'
    metadata.write_text(json.dumps(json.loads(metadata.read_text()) | {'image': 'mine'}))


def test_a_gym_that_has_passed_is_not_checked_again(
    claude: Claude, qa: QA, capsys: pytest.CaptureFixture[str]
) -> None:
    heard = []
    claude.works = [takes(claude, lambda workspace: heard.append(asks(workspace)))]

    assert claude.built() == 0

    assert len(qa.ran) == 1
    (report,), record, out = heard, claude.record(), capsys.readouterr().out
    gym = Path(record.gym_path)
    assert (
        f'\nGym: {gym}\nDeepGym checked exactly these files at '
        f'{report.created_at.astimezone():%H:%M}, with --mode docker, and they passed. It does not '
        f'run that again. To run it all the same: deepgym qa {gym} --mutants --mode docker\n'
    ) in out
    assert 'many minutes' not in out.partition('\nGym: ')[2]
    assert '\nGate passed: pass_at_k, ' in out and ' That is no approval yet: ' in out
    assert record.report == report  # Its time too.
    assert record.environment_sha256 == environment_sha256(load_environment_dir(gym))
    saved = read_report(report_path('pass_at_k', str(gym)))
    assert saved == report.model_copy(update={'folder': str(gym)})


def _adds_a_folder(workspace: Path) -> None:
    (workspace / GYM / 'more').mkdir()


def _removes_it(workspace: Path) -> None:
    (workspace / GYM / 'more').rmdir()


def test_nor_is_one_in_an_image_that_the_person_names(claude: Claude, qa: QA) -> None:
    claude.works = [takes(claude, asks)]

    assert claude.built('--image', 'mine') == 0

    assert len(qa.ran) == 1
    metadata = Path(claude.record().gym_path, 'metadata.json')
    assert json.loads(metadata.read_text())['image'] == 'mine'


@pytest.mark.parametrize(
    'step',
    [
        writes('SOURCE.md', 'And its tests.\n'),
        writes('notes.txt'),
        lambda workspace: (workspace / GYM / '.claude/.cc-writes').mkdir(parents=True),
        lambda workspace: (workspace / GYM / 'controls').chmod(0o700),
        lambda workspace: (workspace / GYM / 'task.md').touch(),
        lambda workspace: [_adds_a_folder(workspace), _removes_it(workspace)],
    ],
    ids=[
        'the source',
        'its own notes',
        'what its CLI leaves',
        'a folder',
        'a time',
        'comes and goes',
    ],
)
def test_what_is_no_part_of_the_gym_changes_nothing(step: Step, claude: Claude, qa: QA) -> None:
    claude.works = [takes(claude, asks, step)]

    assert claude.built() == 0

    assert len(qa.ran) == 1


@pytest.mark.parametrize(
    'step',
    [
        writes(f'{GYM}/task.md'),
        writes(f'{GYM}/verifier.py'),
        writes(f'{GYM}/repo/estimator.py'),
        _names_an_image,
        writes(f'{GYM}/reference_solution.diff', '# The end.\n'),
        writes(f'{GYM}/controls/must_zero/single_draw.diff', '# The end.\n'),
        writes(f'{GYM}/.hidden'),
        writes(f'{GYM}/__pycache__/verifier.cpython-312.pyc'),
        writes(f'{GYM}/.claude/settings.json', '{}'),
        _adds_a_folder,
        lambda workspace: (workspace / GYM / 'verifier.py').chmod(0o755),
        lambda workspace: (workspace / GYM / 'controls/must_zero/single_draw.diff').unlink(),
        lambda workspace: (workspace / GYM).rename(workspace / 'envs/other'),
        lambda workspace: (workspace / 'SOURCE.md').write_text(' \n'),
        lambda workspace: (workspace / 'SOURCE.md').write_bytes(b'\xff'),
        lambda workspace: (workspace / 'SOURCE.md').unlink(),
    ],
    ids=[
        'the task',
        'the verifier',
        'the code',
        'its image',
        'the reference',
        'a control',
        'a hidden file',
        'bytecode',
        'a setting',
        'a folder more',
        'rights',
        'a control less',
        'its name',
        'a source without words',
        'a source that is no text',
        'no source',
    ],
)
def test_anything_else_runs(
    step: Step, claude: Claude, qa: QA, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.works = [takes(claude, asks, step)]

    claude.built()

    assert len(qa.ran) == 2
    assert _NOW.format('docker') in capsys.readouterr().out


def _swaps(workspace: Path) -> None:
    """Put a copy with another verifier in the place of the gym."""
    gym = (workspace / GYM).rename(workspace / 'moved')
    shutil.copytree(gym, workspace / GYM)
    writes(f'{GYM}/verifier.py')(workspace)


@pytest.mark.parametrize(
    ('meanwhile', 'asked'), [(writes(f'{GYM}/verifier.py'), asks), (_swaps, asks_in_vain)]
)
def test_what_changes_while_the_agent_waits_runs(
    meanwhile: Step, asked: Step, claude: Claude, qa: QA
) -> None:
    """By a program that it has left running. Its check has seen the gym as it was before."""
    qa.meanwhile = partial(meanwhile, claude.out)
    claude.works = [takes(claude, asked, lambda _: setattr(qa, 'meanwhile', lambda: None))]

    claude.built()

    assert len(qa.ran) == 2


def test_so_does_a_gym_without_a_folder_that_its_check_has_seen(claude: Claude, qa: QA) -> None:
    claude.works = [takes(claude, _adds_a_folder, asks, _removes_it)]

    claude.built()

    assert len(qa.ran) == 2


def test_a_link_in_its_place_is_refused(
    claude: Claude, qa: QA, capsys: pytest.CaptureFixture[str]
) -> None:
    def links(workspace: Path) -> None:
        task = (workspace / GYM / 'task.md').rename(workspace / 'task.md')
        (workspace / GYM / 'task.md').symlink_to(task)

    claude.works = [takes(claude, asks, links)]

    assert claude.built() == 1

    assert claude.record().report is None
    assert 'passed' not in capsys.readouterr().out


@pytest.mark.parametrize(
    'ends',
    [
        [{'controls': 'fail'}, {}],
        [{}, {'controls': 'fail'}],
        [{'controls': 'inconclusive'}, {}],
        [{}, {'controls': 'inconclusive'}],
        [DOWN, {}],
        [{}, DOWN],
    ],
    ids=['fails', 'then fails', 'open', 'then open', 'breaks', 'then breaks'],
)
def test_a_gym_that_did_not_always_pass_is_checked(
    ends: list[dict[str, str] | Exception], claude: Claude, qa: QA
) -> None:
    steps = [asks_in_vain if end is DOWN else asks for end in ends]
    qa.ends, claude.works = [*ends], [takes(claude, *steps)]

    assert claude.built() == 0

    assert len(qa.ran) == 3


@pytest.mark.parametrize('end', ['fail', 'inconclusive'])
def test_so_is_any_after_a_reference_that_was_not_steady(end: str, claude: Claude, qa: QA) -> None:
    """Here of a gym that the agent has changed since. Chance can pass that one too."""
    qa.ends = [{'deterministic': end}]
    claude.works = [takes(claude, asks, writes(f'{GYM}/verifier.py'), asks)]

    assert claude.built() == 0

    assert len(qa.ran) == 3


def test_so_is_any_gym_that_runs_as_the_person(
    claude: Claude, qa: QA, capsys: pytest.CaptureFixture[str]
) -> None:
    claude.works = [takes(claude, partial(asks, mode='local'))]

    assert claude.built('--mode', 'local', '--unsafe-local-qa') == 0

    assert len(qa.ran) == 2
    assert _NOW.format('local') in capsys.readouterr().out


def test_a_build_that_goes_on_knows_nothing_of_the_checks_before(claude: Claude, qa: QA) -> None:
    claude.works = [takes(claude, asks, stopped), gives_up]
    assert claude.built() == 130

    assert claude.resumed() == 0

    assert len(qa.ran) == 2


def test_a_gym_that_changes_under_a_known_report_is_refused(source: Path, tmp_path: Path) -> None:
    gym = Path(shutil.copytree(source, tmp_path / 'workspace' / GYM))

    def known(*_: object) -> QAReport:
        writes('task.md')(gym)
        return a_report('pass')

    with pytest.raises(ValueError, match='changed during QA'):
        gate_build(gym, 'docker', tmp_path / 'SOURCE.md', runs=known)
