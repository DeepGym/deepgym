"""Which commands a sandbox is told are the policy's, or may run what it left. Until one of those
has started, no failure of the sandbox is the policy's doing (see test_e2b_unresponsive.py)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepgym import cli_runtime
from deepgym.harbor import HarborTask
from deepgym.harbor.agent import run_agent
from deepgym.harbor.grading import grade
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.sandboxes import ExecResult
from deepgym.session import SandboxBackend, Session
from tests.e2b_exec_support import open_e2b
from tests.test_cli_runtime import request
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _IDS, _PASS, _PROBE, _RUN_TESTS, _WORKSPACE
from tests.test_sandboxes import _USERS, FakeSandbox


class _Told(FakeSandbox):
    """Notes every command, and whether it was told by then that the policy is next. A file starts
    nothing, so it is not one."""

    def __init__(self, *answers: tuple[str, str], network_blocked: bool = True) -> None:
        super().__init__(network_blocked, list(answers))
        self.policy_next = self.policy_ran = False
        self.calls: list[tuple[str, bool]] = []

    def exec(self, command: str, **options: object) -> ExecResult:
        self.calls.append((command, self.policy_next))
        return super().exec(command, **options)

    def first(self) -> str | None:
        """The first command after it was told."""
        return next((call for call, told in self.calls if told), None)


def _played(*actions: Action) -> _Told:
    """A sandbox after an episode of *actions*, graded. The environment sets it up with commands of
    its own."""
    box = _Told(_USERS)
    env = MultiTurnEnvironment(
        task='t',
        setup_script='echo setup',
        setup_code='print(1)',
        final_verifier_code='print(1.0)',
        allowed_actions=['bash', 'code', 'write_file', 'done'],
    )
    with Session(env, SandboxBackend(box)) as session:
        session.start()
        assert box.first() is None and len(box.calls) > 3
        for action in actions:
            session.step(action)
        with pytest.raises(Exception, match='verifier|Verifier'):  # the stand-in prints nothing
            session.score()
    return box


def test_a_bash_action_is_the_policys() -> None:
    first = _played(Action(action_type='bash', content='echo mine')).first()

    assert first and first.endswith("bash -c 'echo mine'")


def test_so_is_the_code_of_a_code_action_and_not_the_write_before_it() -> None:
    first = _played(Action(action_type='code', content='print(2)')).first()

    assert first and first.endswith("_step.py'") and 'bash -c' in first


def test_a_file_of_the_policys_runs_under_the_verifier_at_the_earliest() -> None:
    write = Action(action_type='write_file', path='mine.py', content='print(3)')

    box = _played(write, write)

    first = box.first()
    assert first and 'DEEPGYM_DEADLINE' in first
    assert not any(told for call, told in box.calls if 'mine.py' in call)


def test_an_answer_that_reaches_no_sandbox_is_not() -> None:
    assert _played(Action(action_type='done', content='42')).first() is None


def test_a_tools_request_is() -> None:
    box = _Told(_USERS)
    backend = SandboxBackend(box)

    backend.exec_input('python3 runner.py', '{}', 5)

    first = box.first()
    assert first and 'runner.py' in first


def test_an_action_on_a_desktop_is(monkeypatch: pytest.MonkeyPatch) -> None:
    box = _Told(_USERS)
    backend, told = SandboxBackend(box), []
    desktop = SimpleNamespace(act=lambda action: told.append(box.policy_next))
    monkeypatch.setattr(backend, '_need_desktop', lambda what: desktop)

    backend.act(Action(action_type='click', x=1, y=1))

    assert told == [True]


def test_the_script_of_a_harbor_agent_is_and_nothing_before_it() -> None:
    box = _Told(('useradd', f'{_IDS}\n/app'), _PROBE, _ENCODED)

    run_agent(box, HarborTask.from_dir(HELLO), 'echo hello > /app/hello.txt')

    first = box.first()
    assert first and 'bash /opt/deepgym-harbor/agent.sh' in first


def test_the_tests_on_a_clean_grader_are_and_nothing_before_them() -> None:
    """They run what the agent left. Unpacking it does not."""
    box = _Told(('useradd', f'{_IDS}\n/app'), _PROBE, _PASS)

    assert grade(box, HarborTask.from_dir(HELLO), _WORKSPACE, '/app').verifier_result.passed

    first = box.first()
    assert first and _RUN_TESTS in first


def test_a_cli_has_run_once_the_host_saw_it_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Staging and launching it are commands of DeepGym's own."""
    box = _Told(_USERS, network_blocked=False)
    before: list[bool] = []

    def poll(*args: object) -> dict[str, object]:
        before.append(box.policy_ran)
        ended = len(before) == 3
        status = {'exit_code': 0, 'stop_reason': None} if ended else None
        return {'data': '', 'status': status, 'alive': not ended, 'started': len(before) > 1}

    monkeypatch.setattr(cli_runtime, '_poll', poll)
    monkeypatch.setattr(cli_runtime.time, 'sleep', lambda seconds: None)

    SandboxBackend(box).run_cli(request(first_action=True), lambda event: None)

    assert before == [False, False, True] and box.first() is None


def test_one_of_ours_that_still_runs_is_not_the_policys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Commands can run beside each other."""
    for box, _ in open_e2b(monkeypatch, tmp_path):
        with ThreadPoolExecutor(1) as pool:
            ours = pool.submit(box.exec, 'sleep 0.6')
            time.sleep(0.2)
            box.policy_next = True
            ours.result()
        assert not box.policy_ran
        box.exec('true')
        assert box.policy_ran


def test_the_policy_has_run_once_its_command_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Not only once it ended: one of DeepGym's own can run beside it."""
    for box, _ in open_e2b(monkeypatch, tmp_path):
        box.policy_next = True
        with ThreadPoolExecutor(1) as pool:
            policys = pool.submit(box.exec, 'sleep 1')
            while not (box.policy_ran or policys.done()):
                time.sleep(0.01)
            assert not policys.done()
