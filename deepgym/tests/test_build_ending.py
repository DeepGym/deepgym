"""A build ends with its verdict, why, and the one command that comes next."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from deepgym.factory.build_ending import ending
from deepgym.factory.build_record import BuildRecord
from deepgym.factory.builder_gate import MISSING_OLD_CODE
from deepgym.factory.scaffold import scaffold
from deepgym.qa.report import QACheck, QAReport
from tests.test_qa_artifact_checks import _SOUND, _TOTALS, _ledger, _write

_QA = 'deepgym qa /work/ws-gym-1/envs/cents --mutants --mode'


def _record(mode: str = 'local', **changes: object) -> BuildRecord:
    fields = {
        **{'id': '0' * 32, 'source': '/code/my repo', 'source_redacted': False},
        **{'agent': 'claude', 'headless': False, 'mode': mode, 'unsafe_local_qa': mode == 'local'},
        **{'guide': 'CLAUDE.md', 'workspace': '/work/ws', 'gym': 'cents'},
        **{'gym_path': '/work/ws-gym-1/envs/cents', 'started_at': datetime.now(timezone.utc)},
    }
    return BuildRecord(**(fields | changes))


def _gated(mode: str, *checks: QACheck, **changes: object) -> BuildRecord:
    """A build whose gate ended with *checks* after two that passed and one that was skipped."""
    passed = [QACheck(name=name, status='pass', details='') for name in ('controls', 'empty_fails')]
    skipped = QACheck(name='stub_fails', status='skip', details='no function')
    report = QAReport(environment='cents', checks=[*passed, skipped, *checks])
    return _record(mode, report=report, **changes)


def test_a_pass_names_the_count_and_the_approval_that_is_still_to_come() -> None:
    verdict, following = ending(_gated('local')).splitlines()
    assert verdict.startswith('Gate passed: cents, 2 checks passed. That is no approval yet: ')
    assert following == (
        'Next: read /work/ws-gym-1/envs/cents/verifier.py, and approve the gym: '
        f'{_QA} local --approve --by "YOUR NAME"'
    )


def test_a_pass_sends_the_reader_to_the_agents_reasons_too(tmp_path: Path) -> None:
    """With one the agent let a broken version pass. Only a person can judge that."""
    reasons = tmp_path / 'my gym' / 'equivalent_mutants.json'
    reasons.parent.mkdir()
    reasons.touch()
    following = ending(_gated('local', gym_path=str(reasons.parent))).splitlines()[-1]
    assert following.startswith(
        f"Next: read '{reasons.parent}/verifier.py', and the reasons in '{reasons}', and approve "
    )


def test_a_failure_says_what_does_not_hold_and_leaves_the_details_to_the_table() -> None:
    weak = QACheck(name='mutants_killed', status='fail', details='6/14 killed; survived: a; b; c')
    undecided = QACheck(name='build_evidence', status='inconclusive', details='Missing: x')
    verdict, following = ending(_gated('docker', undecided, weak)).splitlines()
    assert verdict == (
        'Gate failed: cents. This does not hold: no small deliberate break of the reference '
        'passes or gets full marks (mutants_killed, details above).'
    )
    assert following == f'Next: correct the gym, then run {_QA} docker'


@pytest.mark.parametrize(
    ('check', 'todo'),
    [('packages_installed', 'install it there'), ('reference_hidden', 'take that away there')],
)
def test_a_failure_of_the_place_does_not_ask_to_correct_the_gym(check: str, todo: str) -> None:
    failed = QACheck(name=check, status='fail', details='what the place has or lacks')
    verdict, following = ending(_gated('local', failed)).splitlines()
    assert verdict.endswith(f'({check}, details above).')
    assert following == f'Next: {todo}, then run {_QA} local'


@pytest.mark.parametrize(
    ('mode', 'check', 'why', 'following'),
    [
        (
            'local',
            QACheck(
                name='build_evidence',
                status='inconclusive',
                details=f'Missing: {MISSING_OLD_CODE}; mutants_killed',
            ),
            f'Missing: {MISSING_OLD_CODE}; mutants_killed.',
            f'Next: add that, then run {_QA} local',
        ),
        (
            'local',
            QACheck(
                name='unchanged_fails',
                status='inconclusive',
                details='case 7 asks for `clean`, a name that only the reference has. Say it',
                reason='case 7 asks for `clean`, a name that only the reference has. Say it',
            ),
            'Case 7 asks for `clean`, a name that only the reference has. Say it.',
            f'Next: change that, then run {_QA} local',
        ),
        (
            'docker',
            QACheck(
                name='mutants_killed',
                status='inconclusive',
                details='amounts.py: reference control timed out\nand a long traceback',
                reason='the control ran out of time.',
            ),
            'mutants_killed: the control ran out of time.',
            f'Next: {_QA} docker',
        ),
        # Neither the same mode nor the same command again would decide this one.
        (
            'daytona',
            QACheck(name='mutants_killed', status='inconclusive', details='the judge is online\nx'),
            'mutants_killed: the judge is online.',
            f'Next: {_QA} docker',
        ),
    ],
    ids=['something-missing', 'something-to-change', 'run-it-again', 'another-mode'],
)
def test_an_undecided_gate_says_why_and_the_one_thing_to_do(
    mode: str, check: QACheck, why: str, following: str
) -> None:
    lines = ending(_gated(mode, check)).splitlines()
    assert lines == [f'Gate inconclusive: cents. {why}', following]


def test_what_only_check_finds_is_checked_again_with_check() -> None:
    """`deepgym qa` alone would pass the gym as it is."""
    unknown = QACheck(name='metadata', status='fail', details='metadata.json: colour: Extra inputs')
    verdict, following = ending(_gated('local', unknown)).splitlines()
    assert verdict == (
        'Gate failed: cents. This does not hold: metadata.json has only keys that DeepGym knows, '
        'each with a value that fits (metadata, details above).'
    )
    check = 'deepgym check /work/ws-gym-1/envs/cents --mode local'
    assert following == f'Next: correct the gym, then run {check} && {_QA} local'


def test_a_multi_turn_gym_whose_solver_writes_code_is_sent_to_e2b(tmp_path: Path) -> None:
    """The same command would end undecided again. One that writes data needs no such mode."""
    undecided = QACheck(name='reference_passes', status='inconclusive', details='no user to run it')
    code = scaffold('cents', 'multi-turn', tmp_path)
    data = _ledger(tmp_path / 'data', _SOUND, _write(_TOTALS))

    needs_e2b = ending(_gated('docker', undecided, gym_path=str(code)))
    assert needs_e2b.splitlines() == [
        'Gate inconclusive: cents. A multi-turn gym whose solver writes code needs --mode e2b.',
        f'Next: deepgym qa {code} --mutants --mode e2b',
    ]
    on_e2b = ending(_gated('e2b', undecided, gym_path=str(code)))
    assert on_e2b.startswith('Gate inconclusive: cents. reference_passes: no user to run it.')
    stays = ending(_gated('docker', undecided, gym_path=str(data)))
    assert stays.endswith(f'Next: deepgym qa {data} --mutants --mode docker')


def test_a_gym_that_qa_skips_is_undecided_too() -> None:
    skipped = QAReport(
        environment='cents',
        checks=[QACheck(name='skipped', status='skip', details='needs an agent')],
    )
    assert ending(_record(report=skipped)).startswith(
        'Gate inconclusive: cents. skipped: needs an agent.'
    )


def test_a_build_without_a_gym_names_the_command_that_starts_it_again() -> None:
    again = "Next: deepgym build '/code/my repo' --agent claude --mode local --unsafe-local-qa"
    no_gym = {'gym': None, 'gym_path': None}
    assert ending(_record(**no_gym)) == again
    hidden = ending(_record(**no_gym, source_redacted=True))
    assert hidden == 'Next: run the same command again'  # The record lacks a part of the source.


def test_a_build_whose_gate_could_not_run_names_the_command_that_runs_it() -> None:
    assert ending(_record('e2b')) == f'Next, once that works: {_QA} e2b'


@pytest.mark.parametrize(
    ('reference', 'claude', 'options'),
    [
        ('reference_solution.diff', '/bin/claude', ['--answers FOLDER', '--second-ai claude']),
        ('reference_solution.diff', None, ['--answers FOLDER']),
        ('reference_solution.py', '/bin/claude', ['--answers FOLDER']),  # It writes patches alone.
        ('reference_actions.json', '/bin/claude', []),  # A multi-turn gym takes no answers.
    ],
)
def test_a_pass_names_what_to_try_before_the_grader_is_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reference: str,
    claude: str | None,
    options: list[str],
) -> None:
    (tmp_path / reference).touch()
    monkeypatch.setattr('deepgym.factory.build_ending.shutil.which', lambda _: claude)

    _, *steps, last = ending(_gated('docker', gym_path=str(tmp_path))).splitlines()

    command = f'deepgym qa {tmp_path} --mutants --mode docker'
    assert [step.rpartition(': ')[2] for step in steps] == [f'{command} {o}' for o in options]
    assert last.startswith(f'{"Then" if options else "Next:"} read {tmp_path}/verifier.py, and ')


@pytest.mark.parametrize('claude', ['/bin/claude', None])
def test_a_grader_that_runs_here_is_read_before_it_scores_answers(
    claude: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'reference_solution.diff').touch()
    (tmp_path / 'equivalent_mutants.json').touch()
    monkeypatch.setattr('deepgym.factory.build_ending.shutil.which', lambda _: claude)

    _, write, read, score, *second, approve = ending(
        _gated('local', gym_path=str(tmp_path))
    ).splitlines()

    command = f'deepgym qa {tmp_path} --mutants --mode local'
    assert write.startswith('Next, before you open the grader: write ') and command not in write
    assert read == (
        f'Then read {tmp_path}/verifier.py, and the reasons in {tmp_path}/equivalent_mutants.json, '
        'since --mode local runs the grader on your own machine as you.'
    )
    assert score == f'Then score your answers: {command} --answers FOLDER'
    assert [line.rpartition(': ')[2] for line in second] == (
        [f'{command} --second-ai claude'] if claude else []
    )
    assert approve == f'Then approve the gym: {command} --approve --by "YOUR NAME"'
