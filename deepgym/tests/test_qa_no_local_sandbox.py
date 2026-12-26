"""Where no local sandbox works, this machine is a provider that does not: QA in local mode says so
once, with what to do, and makes no run."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym.benchmark_envs import RepoPatchEnvironment
from deepgym.bwrap_help import bwrap_help
from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError
from deepgym.factory.scaffold import KINDS, scaffold
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment
from deepgym.qa.outage import QAClient
from deepgym.qa.report import QACheck, QAReport, write_report
from tests.provider_outages import reports_fixture  # noqa: F401
from tests.test_bwrap_help import DENIED, Machine, machine_fixture  # noqa: F401
from tests.test_factory import _cli
from tests.test_harbor_constants import _task
from tests.test_qa_no_verdict import _judged


@pytest.fixture
def no_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test at the first run."""
    for start in ('run', 'run_batch', 'run_episode', 'session'):
        monkeypatch.setattr(DeepGym, start, lambda *args, **options: pytest.fail('a run was made'))


@pytest.mark.usefixtures('no_run')
@pytest.mark.parametrize('kind', KINDS)
def test_qa_names_the_reason_once_and_stops(
    kind: str,
    machine: Machine,
    reports: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first, second = (scaffold(name, kind, tmp_path) for name in ('first', 'second'))
    machine(DENIED, '1\n')

    assert _cli('qa', str(first), str(second), '--mutants') == 2

    out = capsys.readouterr().out
    assert out.count(bwrap_help()) == 1
    assert f'does not work: {second} (1)' in out
    (saved,) = reports.glob('*.json')
    report = QAReport.model_validate_json(saved.read_text(encoding='utf-8'))
    assert [check.name for check in report.checks] == ['reference_passes']
    assert (report.status, bwrap_help() in report.outage.why) == ('inconclusive', True)


@pytest.mark.usefixtures('no_run')
@pytest.mark.parametrize('kind', KINDS)
def test_check_still_reads_the_folder(
    kind: str,
    machine: Machine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('gym', kind, tmp_path)
    machine(None, None)

    assert _cli('check', str(gym)) == 2

    out = capsys.readouterr().out
    assert [line.split()[:2] for line in out.splitlines()[:5]] == [
        ['ok', 'files'],
        ['ok', 'metadata'],
        ['ok', 'verifier_source'],
        ['?', 'reference_passes'],
        ['skip', 'approval'],
    ]
    assert out.count(bwrap_help()) == 1


@pytest.mark.usefixtures('no_run')
def test_an_earlier_report_stays(
    machine: Machine,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    passed = QACheck(name='reference_passes', status='pass', details='score 1.00')
    earlier = QAReport.from_run('gym', [passed]).model_copy(update={'folder': str(gym.resolve())})
    saved = write_report(earlier)
    machine(None, None)

    assert _cli('qa', str(gym)) == 2

    assert f'Report kept: {saved} (pass of ' in capsys.readouterr().out


def test_a_user_who_allows_unsandboxed_runs_gets_them(
    machine: Machine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gym = scaffold('gym', 'function', tmp_path)
    machine(None, None)
    (tmp_path / 'bin' / 'env').symlink_to('/usr/bin/env')  # a solution is started with it
    monkeypatch.setenv('DEEPGYM_ALLOW_UNSANDBOXED', '1')

    assert _cli('check', str(gym)) == 0
    assert 'result: PASS' in capsys.readouterr().out


def test_a_gym_that_local_mode_refuses_keeps_its_own_reason(
    machine: Machine, tmp_path: Path
) -> None:
    harbor = HarborEnvironment.from_task(_task(tmp_path, {'answer': 7}))
    repository = RepoPatchEnvironment(task='t', repo_dir='/repo', test_command='pytest')
    machine(None, None)

    for env in (harbor, repository):
        with pytest.raises(DeepGymError, match='local mode has no'):
            QAClient(DeepGym(mode='local')).run(env, 'an answer')


def test_a_provider_elsewhere_needs_no_sandbox_here(machine: Machine) -> None:
    machine(None, None)
    judged = _judged(1.0)
    dg = SimpleNamespace(backend='e2b', run=lambda env, output: judged)
    env = Environment(task='', verifier_code='report(1.0, {})')

    assert QAClient(dg).run(env, 'an answer') is judged
