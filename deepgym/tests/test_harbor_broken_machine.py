"""A Harbor run on E2B whose machine is measured to be broken: the agent's own, a grader that boots
from its machine, or a clean one. It is the agent's 0 once something of the agent has run there."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxUnresponsiveError
from deepgym.models import RunResult
from tests.e2b_exec_support import page
from tests.test_harbor_isolation import _ENCODED, _PASS, _RUN_TESTS
from tests.test_harbor_snapshot import Service, _task, snapshot_service  # noqa: F401

_FILE = 'a file'
_BOOT = 'chmod -R go-w'


def _measured() -> Exception:
    error = SandboxUnresponsiveError('it answers nothing')
    error.__cause__ = ConnectionError('E2B lost it')
    return error


def _run(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    step: str,
    *,
    started: bool,
    snapshot: bool = True,
    broken: Callable[[], Exception] = _measured,
) -> RunResult:
    """A run whose *machine* fails at the command with *step* in it as *broken*, before that has
    *started* or after, or at a file. Its grader boots from the agent's machine, or from a clean
    one."""
    create = service.create

    def breaking(*, template: str, **options: object) -> object:
        box = create(template=template, **options)
        if (len(opened) == 1) is (machine == 'grader'):
            run, write = box.commands.run, box.files.write

            def fail(script: str, **options: object) -> object:
                if step not in script:
                    return run(script, **options)
                if not started:
                    raise broken()
                handle = run('true', **options)
                handle.wait = lambda **heard: (_ for _ in ()).throw(broken())
                return handle

            def refuse(*args: object, **options: object) -> None:
                if step == _FILE:
                    raise broken()
                write(*args, **options)

            box.commands.run, box.files.write = fail, refuse
        opened.append(template)
        return box

    opened: list[str] = []
    monkeypatch.setattr('e2b.Sandbox.create', breaking)
    if not snapshot:
        service.agent.answers.append(_ENCODED)
        service.grader.answers.append(_PASS)
    task = _task(tmp_path) if snapshot else _task(tmp_path, 'artifacts=["/app/hello.txt"]')
    (result,) = DeepGym(mode='e2b').run_batch(task, ['true']).results
    return result


@pytest.mark.parametrize(
    ('machine', 'step', 'started'),
    [
        ('agent', '/agent.sh', True),
        ('agent', 'realpath -- /app', False),  # once the script ended
        ('grader', _BOOT, False),
        ('grader', 'realpath -- /app', False),
        ('grader', 'rm -rf /tests /solution', True),
        ('grader', 'chown -hR 0:0 /app', True),  # as it takes over what the agent left
        ('grader', _FILE, False),
        ('grader', _RUN_TESTS, False),
        ('grader', _RUN_TESTS, True),
    ],
)
def test_where_the_agent_ran_it_is_its_zero(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    step: str,
    started: bool,
) -> None:
    """Whether that command started or not. A grader from its snapshot is such a machine from the
    boot on. The metrics name it, so whoever trains sees how often that happens."""
    result = _run(tmp_path, service, monkeypatch, machine, step, started=started)

    assert result.has_verdict and result.score == 0
    assert result.error_type == 'policy_sandbox_failure' and 'answers nothing' in result.output
    assert result.metrics and result.metrics['failure_kind'] == 'SandboxUnresponsiveError'


@pytest.mark.parametrize(
    ('machine', 'step', 'started'),
    [
        ('agent', _BOOT, True),
        ('agent', 'useradd', True),
        ('agent', _FILE, False),
        ('agent', '/agent.sh', False),  # its script never started
        ('grader', _BOOT, False),
        ('grader', 'tar ', True),  # unpacking what it left runs nothing of it
        ('grader', _FILE, False),
        ('grader', _RUN_TESTS, False),
    ],
)
def test_where_nothing_of_the_agent_ran_there_is_no_verdict(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    step: str,
    started: bool,
) -> None:
    result = _run(tmp_path, service, monkeypatch, machine, step, started=started, snapshot=False)

    assert not result.has_verdict and result.error_type == 'sandbox_error'
    assert 'answers nothing' in result.output


def test_on_a_clean_grader_it_is_the_agents_zero_once_the_tests_started(
    tmp_path: Path, service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(
        tmp_path, service, monkeypatch, 'grader', _RUN_TESTS, started=True, snapshot=False
    )

    assert result.has_verdict and result.score == 0
    assert result.metrics and result.metrics['failure_kind'] == 'SandboxUnresponsiveError'


@pytest.mark.parametrize('started', [True, False])
@pytest.mark.parametrize(
    ('machine', 'step'),
    [('agent', '/agent.sh'), ('agent', 'realpath -- /app'), ('grader', _RUN_TESTS)],
)
def test_a_page_in_place_of_an_answer_is_no_doing_of_the_agents(
    tmp_path: Path,
    service: Service,
    monkeypatch: pytest.MonkeyPatch,
    machine: str,
    step: str,
    started: bool,
) -> None:
    result = _run(tmp_path, service, monkeypatch, machine, step, started=started, broken=page)

    assert not result.has_verdict and result.error_type == 'sandbox_error'
