"""A build's record file keeps what the agent, the gate or an error wrote redacted by the
build's own redaction, and keeps whole what DeepGym and the person set, which a rerun reads.
Every key here is fake."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.factory.build_store import BuildLog, build_file, load_build, load_builds
from deepgym.factory.builder_credentials import HostCredential, trace_scrubber
from deepgym.qa.report import QACheck, QAReport
from deepgym.redaction import MARK
from tests import test_builder
from tests.agents.test_trace_redaction import KEY
from tests.build_records import a_record, a_report
from tests.test_builder import _install
from tests.test_redacted_traces import PASSWORD, REVEALED

source = test_builder.source  # The same fixture, bound here so pytest finds it by name.
WRITTEN = {'error', 'gym', 'gym_path', 'report'}


def test_a_record_keeps_what_the_gate_and_an_error_said_redacted(
    tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    _install('claude', source, 'left_a_gym', tmp_path, monkeypatch)
    provider = 'plainProviderKey'  # Only the build knows it is a key: it looks like none.
    monkeypatch.setenv('ANTHROPIC_API_KEY', provider)
    checks = [QACheck(name='reference_passes', status='fail', details=REVEALED)]
    monkeypatch.setattr('deepgym.factory.host_cli.check_cli', Mock(return_value='2.1.352'))
    stand_ins = {
        'builder.gate_build': Mock(return_value=QAReport(environment='pass_at_k', checks=checks)),
        # Only the report's NAME=value line shows the password is one.
        'builder_steps.write_report': Mock(
            side_effect=OSError(f'{KEY} refused {provider} for {PASSWORD}')
        ),
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setattr(f'deepgym.factory.{name}', stand_in)
    args = ['deepgym', 'build', str(source), '--agent', 'claude', '--headless', '--mode', 'local']
    monkeypatch.setattr(sys, 'argv', [*args, '--unsafe-local-qa', '--out', str(tmp_path / 'out')])

    with pytest.raises(SystemExit):
        main()

    (record,) = load_builds(builds_dir)
    stored = build_file(builds_dir, record.id, '.json').read_text()
    assert [secret for secret in (KEY, provider, PASSWORD) if secret in stored] == []
    assert record.error == f'{MARK} refused {MARK} for {MARK}'
    assert record.report.checks[0].details == f'DB_PASSWORD={MARK}\n'
    assert (record.status, record.gym, record.source) == ('gate_failed', 'pass_at_k', str(source))


def test_only_what_the_agent_the_gate_or_an_error_wrote_is_redacted(builds_dir: Path) -> None:
    # The build hides its source's query values wherever they show, short ones as written.
    source = 'https://example.com/repo?gym=ledger&since=2026&state=fail&by=name'
    scrub = trace_scrubber(source, HostCredential({}, {}, frozenset()))
    gym = {'gym': 'ledger', 'gym_path': '/work/ledger-gym-1/envs/ledger'}
    record = a_record(workspace='/work/ledger', error='ledger said fail', **gym)
    with BuildLog.start(record, scrub) as log:
        log.gated(a_report('fail'), None)

    stored = load_build(builds_dir, record.id)

    assert (stored.gym, stored.gym_path, stored.error, stored.report.environment) == (
        MARK, f'/work/{MARK}-gym-1/envs/{MARK}', f'{MARK} said {MARK}', MARK,
    )  # fmt: skip
    # Its times, statuses and field names are DeepGym's; its workspace, the person's.
    assert stored.model_dump(exclude=WRITTEN) == log.record.model_dump(exclude=WRITTEN)
    assert stored.report.model_dump(exclude={'environment'}) == log.record.report.model_dump(
        exclude={'environment'}
    )
