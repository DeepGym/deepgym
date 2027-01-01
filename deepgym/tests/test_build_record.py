"""The record a build keeps of itself: how each ending is written, and read back."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory.build_record import BadGymError, build_exit_code
from deepgym.factory.build_store import (
    BuildLog,
    build_file,
    load_build,
    load_builds,
    new_build_id,
    read_events,
    session_events,
)
from deepgym.factory.builder_gate import GateNotRunError
from deepgym.factory.builder_session import Session
from deepgym.qa.report import QAReport
from deepgym.redaction import MARK, redactor
from tests.build_records import AGENT_CRASH, HALF_EMOJI, WAIT_SECONDS, a_record, a_report, until
from tests.trace_samples import TOO_DEEP


@pytest.mark.parametrize(
    ('report', 'status', 'code'),
    [
        (a_report('pass'), 'gate_passed', 0),
        (a_report('fail'), 'gate_failed', 1),
        (a_report('inconclusive'), 'gate_inconclusive', 2),
        (a_report('skip'), 'gate_inconclusive', 2),
    ],
)
def test_a_gate_report_ends_the_build_with_its_status_and_exit_code(
    report: QAReport, status: str, code: int, builds_dir: Path
) -> None:
    with BuildLog.start(a_record(), redactor(())) as log:
        assert load_build(builds_dir, log.record.id).status == 'running'
        log.gated(report, 'ab' * 32)

    stored = load_build(builds_dir, log.record.id)

    assert (stored.status, stored.exit_code) == (status, code) == (status, build_exit_code(report))
    assert stored.report == report and stored.environment_sha256 == 'ab' * 32
    assert stored.error is None and stored.finished_at >= stored.started_at


def _after_ctrl_c(error: Exception) -> Exception:
    """*error*, as a ``finally`` raises it whose print nobody reads: Ctrl-C ended a tee too."""
    error.__context__ = KeyboardInterrupt()
    return error


@pytest.mark.parametrize(
    ('gym', 'error', 'status', 'code'),
    [
        (None, AGENT_CRASH, 'agent_crashed', 2),
        ('ledger', BadGymError('Stale builder control: controls/x', 'Next: '), 'gate_failed', 1),
        ('ledger', GateNotRunError("No module named 'modal'"), 'gate_not_run', 2),
        (None, KeyboardInterrupt(), 'interrupted', 130),
        ('ledger', KeyboardInterrupt(), 'interrupted', 130),
        ('ledger', _after_ctrl_c(BrokenPipeError()), 'interrupted', 130),
    ],
)
def test_an_error_ends_the_build_by_what_the_agent_had_left(
    gym: str | None, error: BaseException, status: str, code: int, builds_dir: Path
) -> None:
    with pytest.raises(type(error)), BuildLog.start(a_record(), redactor(())) as log:
        if gym:
            log.update(gym=gym)
        raise error

    stored = load_build(builds_dir, log.record.id)

    assert (stored.status, stored.exit_code, stored.gym) == (status, code, gym)
    assert stored.error == (None if status == 'interrupted' else str(error))
    assert stored.report is None and stored.finished_at is not None


@pytest.mark.parametrize(
    ('error', 'code'), [(OSError('No space left on device'), 2), (KeyboardInterrupt(), 130)]
)
def test_an_error_after_the_gate_reported_keeps_the_gates_status(
    error: BaseException, code: int, builds_dir: Path
) -> None:
    report = a_report('pass')
    with pytest.raises(type(error)), BuildLog.start(a_record(), redactor(())) as log:
        log.update(gym='ledger')
        log.gated(report, None)
        raise error  # Saving the QA report failed, say.

    stored = load_build(builds_dir, log.record.id)

    assert (stored.status, stored.exit_code, stored.report) == ('gate_passed', code, report)
    assert stored.error == (None if code == 130 else str(error))


def test_a_record_left_running_by_a_killed_build_reads_as_interrupted(builds_dir: Path) -> None:
    record = a_record()
    script = (
        'import sys, time\n'
        'from deepgym.factory.build_record import BuildRecord\n'
        'from deepgym.factory.build_store import BuildLog\n'
        'from deepgym.redaction import redactor\n'
        'BuildLog.start(BuildRecord.model_validate_json(sys.argv[1]), redactor(()))\n'
        'time.sleep(600)\n'
    )
    build = subprocess.Popen([sys.executable, '-c', script, record.model_dump_json()])
    try:
        until(lambda: load_build(builds_dir, record.id))
        assert load_build(builds_dir, record.id).status == 'running'
    finally:
        build.kill()
        build.wait()

    stored = load_build(builds_dir, record.id)

    assert stored.status == 'interrupted'
    assert stored.finished_at is None and stored.exit_code is None
    assert [listed.status for listed in load_builds(builds_dir)] == ['interrupted']
    on_disk = json.loads(build_file(builds_dir, record.id, '.json').read_text())
    assert on_disk['status'] == 'running'  # Read that way, never written back.


def test_a_build_that_ends_while_it_is_read_reads_as_it_ended(
    builds_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = BuildLog.start(a_record(), redactor(()))

    def end_the_build(_lock: Path) -> bool:
        """Stand in for the look at the lock: the build ends just before it, and lets go."""
        log.gated(a_report('pass'), None)
        log.__exit__(None, None, None)
        return False

    monkeypatch.setattr('deepgym.factory.build_store._held', end_the_build)

    stored = load_build(builds_dir, log.record.id)

    assert stored.status == 'gate_passed'


def test_ctrl_c_writes_interrupted_and_exits_130(tmp_path: Path, builds_dir: Path) -> None:
    source = tmp_path / 'repo'
    source.mkdir()
    agent = tmp_path / 'bin' / 'claude'
    agent.parent.mkdir()
    agent.write_text(
        f'#!{sys.executable}\nimport json, time\n'
        'print(json.dumps({"type": "message", "text": "Reading the source"}), flush=True)\n'
        'time.sleep(120)\n'
    )
    agent.chmod(0o755)
    env = os.environ | {
        'PATH': os.pathsep.join([str(agent.parent), os.environ['PATH']]),
        'HOME': str(tmp_path / 'home'),  # Nothing it stores can reach the developer's home.
        'DEEPGYM_QA_DIR': str(tmp_path / 'qa'),
        'ANTHROPIC_API_KEY': 'not-a-real-key',  # The host login the build passes on.
    }
    # A test runner started in the background has Ctrl-C switched off; a terminal has not.
    deepgym = (
        'import signal\nsignal.signal(signal.SIGINT, signal.default_int_handler)\n'
        'from deepgym.cli import main\nfrom deepgym.factory import builder, host_cli\n'
        'builder.check_node = lambda agent, binary: None\n'
        'host_cli.check_cli = lambda agent, binary, source: "2.1.352"\nmain()\n'
    )
    command = ['build', str(source), '--agent', 'claude', '--headless', '--mode', 'local']
    output = tmp_path / 'output.txt'
    with output.open('w') as said:
        build = subprocess.Popen(
            [sys.executable, '-X', 'faulthandler', '-c', deepgym, *command, '--unsafe-local-qa'],
            cwd=tmp_path,
            env=env,
            stdout=said,
            stderr=subprocess.STDOUT,
        )

    def has_begun() -> bool:
        return [len(read_events(builds_dir, b.id)) for b in load_builds(builds_dir)] == [1]

    try:
        until(lambda: has_begun() or build.poll() is not None)
        running = load_builds(builds_dir)[0].status
        build.send_signal(signal.SIGINT)
        build.wait(WAIT_SECONDS)
    finally:
        build.send_signal(signal.SIGABRT)  # one that hangs says where each of its threads stands
        build.wait()
        print(output.read_text())  # pytest shows it if this test fails

    (stored,) = load_builds(builds_dir)

    assert build.returncode == 130 and 'Interrupted.' in output.read_text()
    assert (running, stored.status, stored.exit_code) == ('running', 'interrupted', 130)
    assert stored.finished_at is not None and stored.error is None and stored.report is None
    assert read_events(builds_dir, stored.id) == [{'type': 'message', 'text': 'Reading the source'}]


def test_lines_are_redacted_as_they_arrive_and_as_one_stream_when_the_agent_exits(
    tmp_path: Path, builds_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')
    key = 'sk-' + 'k' * 40
    lines = [f'whole {key}', f'cut {key[:20]}', f'{key[20:]} here']
    result = subprocess.CompletedProcess(['claude', '--print'], 0, '\n'.join(lines) + '\n')
    with BuildLog.start(a_record(), redactor(())) as log:
        session = Session(log, redactor({key}))
        for line in lines:
            session.line(f'{line}\n')
        live = read_events(builds_dir, log.record.id)
        session.store(result, log.record.started_at, 'Build one gym', '/src/repo', 'The guide')
        session.line('{"type": "late"}\n')
        log.gated(a_report('pass'), None)

    final = read_events(builds_dir, log.record.id)

    # Half a key on a line of its own is not known for one until the stream is read whole.
    assert live == [
        {'stdout': f'whole {MARK}'},
        {'stdout': f'cut {key[:20]}'},
        {'stdout': f'{key[20:]} here'},
    ]
    assert len(final) == 3 and 'kkkk' not in json.dumps(final)  # The late line is not kept.
    assert load_build(builds_dir, log.record.id).trace_id is not None


def test_half_an_emoji_in_the_agents_output_is_kept(builds_dir: Path) -> None:
    event = {'type': 'message', 'text': f'cut here {HALF_EMOJI}'}
    with BuildLog.start(a_record(error=f'said {HALF_EMOJI}'), redactor(())) as log:
        Session(log, redactor(())).line(json.dumps(event) + '\n')
        log.session([event, event])
        log.gated(a_report('pass'), None)

    assert read_events(builds_dir, log.record.id) == [event, event]
    assert load_build(builds_dir, log.record.id).error == f'said {HALF_EMOJI}'


def test_a_line_being_written_is_not_served_yet(builds_dir: Path) -> None:
    with BuildLog.start(a_record(), redactor(())) as log:
        log.event({'type': 'message'})
        with build_file(builds_dir, log.record.id, '.jsonl').open('a') as session:
            session.write('{"type": "resu')
        events = read_events(builds_dir, log.record.id)
        log.gated(a_report('pass'), None)

    assert events == [{'type': 'message'}]


def test_session_text_reads_as_events() -> None:
    text = '{"type":"message"}\nnot json\n\n[1, 2]\n{"cut": \n'

    assert session_events(text) == [
        {'type': 'message'},
        {'stdout': 'not json'},
        {'stdout': '[1, 2]'},
        {'stdout': '{"cut": '},
    ]


@pytest.mark.parametrize(
    'line',
    [
        '{"cost": NaN}',
        '{"usage": {"cost": [-Infinity]}}',
        '{"cost": 1e999}',
        '{"a":' * 300 + '1' + '}' * 300,
        '{"a":' * 100_000 + '1' + '}' * 100_000,
    ],
    ids=['NaN', 'infinity', 'a float too large', 'nested 300 deep', 'nested 100,000 deep'],
)
def test_a_line_json_cannot_carry_is_kept_as_text(line: str, builds_dir: Path) -> None:
    with BuildLog.start(a_record(), redactor(())) as log:
        Session(log, redactor(())).line(f'{line}\n')
        log.gated(a_report('pass'), None)

    assert session_events(line) == read_events(builds_dir, log.record.id) == [{'stdout': line}]


def test_a_record_whose_times_have_no_zone_is_not_one(builds_dir: Path) -> None:
    kept = a_record()
    with BuildLog.start(kept, redactor(())) as log:
        log.gated(a_report('pass'), None)
    naive = json.loads(build_file(builds_dir, kept.id, '.json').read_text())
    naive |= {'id': 'd' * 32, 'started_at': '2026-12-03T09:00:00'}
    build_file(builds_dir, naive['id'], '.json').write_text(json.dumps(naive))

    assert [record.id for record in load_builds(builds_dir)] == [kept.id]
    assert load_build(builds_dir, naive['id']) is None


def test_a_record_nested_too_deep_is_skipped(
    builds_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    kept = a_record()
    with BuildLog.start(kept, redactor(())) as log:
        log.gated(a_report('pass'), None)
    build_file(builds_dir, 'e' * 32, '.json').write_text(TOO_DEEP)

    assert [record.id for record in load_builds(builds_dir)] == [kept.id]
    assert load_build(builds_dir, 'e' * 32) is None
    assert caplog.text.count('Skipping build record') == 1  # However often it is read.


def test_a_build_id_names_files_so_only_hex_is_one(
    builds_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_BUILD_ID', '../escape')
    with pytest.raises(ValueError, match='32 lowercase hex digits'):
        new_build_id()
    monkeypatch.setenv('DEEPGYM_BUILD_ID', 'c' * 32)
    taken = a_record(id=new_build_id())
    with BuildLog.start(taken, redactor(())) as log:
        log.gated(a_report('pass'), None)

    with pytest.raises(ValueError, match='Cannot write the build record'):
        BuildLog.start(taken, redactor(()))
    assert load_build(builds_dir, '../' + taken.id) is None
    assert load_build(builds_dir, taken.id).status == 'gate_passed'


def test_a_record_that_cannot_be_written_later_does_not_stop_the_build(
    builds_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with BuildLog.start(a_record(), redactor(())) as log:
        stored = build_file(builds_dir, log.record.id, '.json')
        stored.unlink()
        stored.mkdir()  # Nothing can take a folder's place, whoever runs the test.
        build_file(builds_dir, log.record.id, '.jsonl').mkdir()
        log.update(gym='ledger')
        log.event({'type': 'message'})
        stored.rmdir()
        log.gated(a_report('pass'), None)

    err = capsys.readouterr().err

    assert err.count('Build record could not be written') == 1
    kept = load_build(builds_dir, log.record.id)
    assert (kept.status, kept.gym) == ('gate_passed', 'ledger')
