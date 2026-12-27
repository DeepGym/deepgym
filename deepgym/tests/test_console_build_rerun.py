"""POST /api/builds/{id}/rerun: the same build again, headless, as a process of its own."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.console.build_rerun import start_again
from deepgym.console.builds import LOCAL_BUILD_DISABLED, SOURCE_NOT_KEPT
from deepgym.factory.build_store import build_file
from tests.build_records import AGENT_CRASH, a_build, until
from tests.console_client import make_client
from tests.test_qa_mutants import needs_sandbox


@pytest.mark.parametrize(
    ('fields', 'allow_local_exec', 'refusal'),
    [
        ({'source_redacted': True}, True, SOURCE_NOT_KEPT),
        ({'mode': 'local', 'unsafe_local_qa': True}, False, LOCAL_BUILD_DISABLED),
    ],
)
def test_a_build_that_may_not_start_from_the_ui_is_refused_before_any_process(
    tmp_path: Path, builds_dir: Path, fields: dict, allow_local_exec: bool, refusal: str
) -> None:
    build = a_build(AGENT_CRASH, **fields)
    before = sorted(builds_dir.iterdir())
    client = make_client(tmp_path, allow_local_exec=allow_local_exec)

    response = client.post(f'/api/builds/{build.id}/rerun', json={})

    assert (response.status_code, response.json()['detail']) == (409, refusal)
    assert sorted(builds_dir.iterdir()) == before


def _first_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Record a local Codex build to run again, with only a stand-in for the CLI in reach."""
    (tmp_path / 'repo').mkdir()
    (tmp_path / 'bin').mkdir()
    # No real agent CLI can start. The build looks for the system's sandbox before it does.
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}:/usr/bin:/bin')
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))  # Nor can its trace reach a real home.
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    monkeypatch.setenv('CODEX_API_KEY', 'not-a-real-key')  # The host login the build passes on.
    (tmp_path / 'asked.md').write_text('Dates before 1970 fail.')
    first = a_build(
        AGENT_CRASH,
        source=str(tmp_path / 'repo'),
        agent='codex',
        mode='local',
        unsafe_local_qa=True,
        request=str(tmp_path / 'asked.md'),
        headless=False,
        workspace=str(tmp_path / 'work' / 'deepgym-build-1'),
    )
    (tmp_path / 'work').mkdir()
    return first.id


@needs_sandbox
def test_run_again_starts_the_same_build_headless_in_its_own_process(
    tmp_path: Path, builds_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _first_build(tmp_path, monkeypatch)
    # As npm's Codex is, a script for node, with a stand-in for node.
    programs = {
        'codex': '#!/usr/bin/env node\n',
        'node': f'#!{sys.executable}\nimport json, sys\n'
        'if sys.argv[2] in ("--version", "sandbox"):\n    sys.exit(print("codex-cli 1"))\n'
        'print(json.dumps({"type": "message", "text": "Reading the source"}))\nsys.exit(17)\n',
    }
    for name, text in programs.items():
        (tmp_path / 'bin' / name).write_text(text)
        (tmp_path / 'bin' / name).chmod(0o755)
    # The user's own file beside the old workspace: the new build must not run it as json.
    (tmp_path / 'work' / 'json.py').write_text('raise SystemExit("Error: work/json.py ran")\n')
    # The new build runs in another folder than the server, and must find the same records.
    monkeypatch.chdir(tmp_path)
    client = make_client(tmp_path, allow_local_exec=True, builds_dir=Path(builds_dir.name))

    response = client.post(f'/api/builds/{first}/rerun', json={})
    started = response.json()
    until(lambda: client.get(f'/api/builds/{started["id"]}').json()['status'] != 'running')
    ended = client.get(f'/api/builds/{started["id"]}').json()

    assert response.status_code == 202 and started['id'] != first
    assert (started['source'], started['agent'], started['headless']) == (
        str(tmp_path / 'repo'),
        'codex',
        True,
    )
    assert (ended['status'], ended['exit_code']) == ('agent_crashed', 1)
    assert ended['error'] == 'codex exited with code 17. QA did not run.'
    assert ended['session']['events'] == [{'type': 'message', 'text': 'Reading the source'}]
    assert ended['session']['trace_id'] is not None
    beside = tmp_path / 'work' / f'deepgym-build-{started["id"][:8]}'
    assert Path(ended['workspace']) == beside
    asked = Path(os.path.realpath(builds_dir)) / started['id'] / 'REQUEST.md'
    assert ended['command'].endswith(
        f'--agent codex --headless --mode local --unsafe-local-qa --request {asked}'
    )
    assert asked.read_text() == (beside / 'REQUEST.md').read_text() == 'Dates before 1970 fail.'
    assert 'Workspace: ' in build_file(builds_dir, started['id'], '.log').read_text()
    assert client.get('/api/builds').json()['total'] == 2


def test_a_new_build_is_told_the_servers_qa_folder_by_its_whole_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given: dict[str, object] = {}

    def no_process(_command: list[str], **options: object) -> None:
        given.update(options)
        raise OSError('no process in this test')

    monkeypatch.setattr(subprocess, 'Popen', no_process)
    monkeypatch.chdir(tmp_path)  # The new build starts in another folder than this one.

    with pytest.raises(ValueError, match='no process in this test'):
        start_again(a_build(AGENT_CRASH), tmp_path / 'builds', Path('qa'))

    assert given['env']['DEEPGYM_QA_DIR'] == str(tmp_path.resolve() / 'qa')


def test_run_again_says_why_the_build_did_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _first_build(tmp_path, monkeypatch)
    client = make_client(tmp_path, allow_local_exec=True)

    response = client.post(f'/api/builds/{first}/rerun', json={})

    assert response.status_code == 409
    assert response.json()['detail'] == (
        'codex is not on PATH. Install and sign in to the CLI first.'
    )
    assert client.get('/api/builds').json()['total'] == 1
    assert not list((tmp_path / 'work').iterdir())
