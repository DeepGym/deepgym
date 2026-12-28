"""A credential that an error repeats is not kept: not in an answer of the DeepGym UI, a log of a
sandbox provider, or what a trainer's integration logs."""

from __future__ import annotations

import asyncio
import subprocess
import time
import types
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from deepgym import cli_relay_retry
from deepgym.answer_clock import AnswerClock
from deepgym.console import sandboxes as console_sandboxes
from deepgym.console.qa import load_reports
from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.factory.build_store import build_file
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.grade_gym import GradeGym
from deepgym.integrations import openrlhf
from deepgym.models import Environment
from deepgym.qa.report import QACheck, QAReport
from deepgym.sandboxes import ExecResult
from deepgym.sandboxes.docker import DockerContainer
from tests.build_records import a_record
from tests.harbor_grade_support import E2B, e2b_fixture, stub_registry  # noqa: F401
from tests.repeated_credentials import Repeated, repeated_fixture  # noqa: F401
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _box
from tests.test_integrations_verl_tool import _tool, verl  # noqa: F401


def _raises(error: Exception) -> Callable[..., object]:
    def fail(*args: object, **kwargs: object) -> object:
        raise error

    return fail


def _lost_once(error: Exception) -> Callable[[], str]:
    """A call that raises *error*, and answers when it is made again."""
    answers = iter([error, 'done'])

    def call() -> str:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return call


# --- the DeepGym UI --------------------------------------------------------------------


def test_a_saved_report(repeated: Repeated, tmp_path: Path) -> None:
    saved = QAReport(
        environment='gym',
        checks=[QACheck(name='a', status='inconclusive', details=repeated.said, reason='lost')],
    )
    (tmp_path / 'gym.json').write_text(saved.model_dump_json())

    (shown,) = load_reports(tmp_path)

    assert repeated.hidden_in(shown.checks[0].details) and shown.checks[0].reason == 'lost'
    assert shown.created_at == saved.created_at


def test_a_saved_build(client: TestClient, repeated: Repeated, builds_dir: Path) -> None:
    """Its page shows the gate's checks, and the error that ended the build."""
    check = QACheck(name='a', status='inconclusive', details=repeated.said, reason=repeated.said)
    record = a_record(error=repeated.said, report=QAReport(environment='gym', checks=[check]))
    builds_dir.mkdir(exist_ok=True)
    build_file(builds_dir, record.id, '.json').write_text(record.model_dump_json())

    page = client.get(f'/api/builds/{record.id}').json()

    (shown,) = page['gate']['checks']
    assert repeated.hidden_in(shown['details']) and repeated.hidden_in(shown['reason'])
    assert repeated.hidden_in(page['error'])


def test_the_sandboxes_page(
    client: TestClient, repeated: Repeated, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = _raises(SandboxError(repeated.said))
    monkeypatch.setattr(
        console_sandboxes,
        '_PROVIDERS',
        {'docker': types.SimpleNamespace(running=failed, remove=failed)},
    )

    (listed,) = client.get('/api/sandboxes').json()
    refused = client.delete('/api/sandboxes/docker/deepgym-ab12')

    assert repeated.hidden_in(listed['error']) and refused.status_code == 502
    assert repeated.hidden_in(refused.json()['detail'])


# --- logs of the sandbox providers -----------------------------------------------------


def test_a_container_that_was_not_removed(
    repeated: Repeated, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def docker(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        failed = argv[1] in ('rm', 'ps')
        return subprocess.CompletedProcess(argv, int(failed), b'', repeated.said.encode())

    monkeypatch.setattr(subprocess, 'run', docker)

    assert DockerContainer(image='img').delete() is False
    assert repeated.hidden_in(caplog.text)


def test_a_daytona_sandbox_that_does_not_answer(
    repeated: Repeated, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    daytona = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import sandbox, windows

    box = types.SimpleNamespace(
        id='quiet', refresh_activity=_raises(daytona.DaytonaError(repeated.said))
    )
    rounds = iter([False, True])
    closed = types.SimpleNamespace(wait=lambda seconds: next(rounds), is_set=lambda: False)
    sandbox._keep_alive(box, closed)
    assert 'Could not report activity' in caplog.text and repeated.hidden_in(caplog.text)

    caplog.clear()
    monkeypatch.setattr(windows.time, 'sleep', lambda seconds: None)
    call = _lost_once(daytona.DaytonaConnectionError(repeated.said))
    assert windows.WindowsSandbox._retried(types.SimpleNamespace(id='quiet'), call) == 'done'
    assert 'Sending a request' in caplog.text and repeated.hidden_in(caplog.text)


def test_a_call_that_is_sent_again(
    repeated: Repeated, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(cli_relay_retry.time, 'sleep', lambda seconds: None)
    call = _lost_once(httpx.ConnectError(repeated.said))

    assert cli_relay_retry.again('the poll', call) == 'done'

    assert 'Sending the poll again' in caplog.text and repeated.hidden_in(caplog.text)


def test_an_e2b_template_that_was_not_deleted(
    e2b: E2B, repeated: Repeated, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from deepgym.sandboxes.e2b import images

    monkeypatch.setattr(images, 'delete_template', _raises(ConnectionError(repeated.said)))
    gym = GradeGym('e2b')
    gym._built.append('built')

    assert gym.clean_up().not_deleted == ['built'] and repeated.hidden_in(caplog.text)


def test_a_reward_that_a_dead_sandbox_kept(
    repeated: Repeated, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, grader = _box(_ENCODED), _box()
    boxes = iter((agent, grader))
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: next(boxes))
    answer = grader.exec

    def die(command: str, **kwargs: object) -> ExecResult:
        if 'for name in reward.json' in command:
            raise SandboxDiedError(repeated.said)
        return answer(command, **kwargs)

    monkeypatch.setattr(grader, 'exec', die)

    (result,) = local_dg.run_batch(HarborEnvironment.from_dir(HELLO), ['true']).results

    assert result.has_verdict and 'the reward tests/test.sh left could not be read' in result.output
    assert repeated.hidden_in(result.output)


# --- trainers --------------------------------------------------------------------------


def test_what_verl_logs(
    verl: types.ModuleType,  # noqa: F811
    repeated: Repeated,
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = verl._no_verdict(SandboxError(repeated.said))
    assert repeated.hidden_in(caplog.text) and repeated.hidden_in(result.output)

    caplog.clear()
    tool = _tool(verl)
    tool._sessions['e'] = types.SimpleNamespace(
        sandbox_id='s', close=_raises(SandboxError(repeated.said))
    )
    asyncio.run(tool.finish('e', score=False))
    assert 'Could not delete sandbox s' in caplog.text and repeated.hidden_in(caplog.text)


def test_what_openrlhf_logs(
    repeated: Repeated,
    local_dg: DeepGym,
    sorting_env: Environment,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(local_dg, 'run', _raises(httpx.ConnectError(repeated.said)))

    outcome = openrlhf._grade(local_dg, sorting_env, 'x', time.monotonic() + 60, AnswerClock())

    assert outcome.error_type == 'unknown_error'
    assert repeated.hidden_in(caplog.text) and repeated.hidden_in(outcome.why)
