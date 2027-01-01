"""A run that Ctrl-C cuts off has no score. Its judge or its sandbox is ended from here, and that
looks as if its answer had done it, which is a judged 0."""

from __future__ import annotations

import os
import signal
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.cli_runtime import CliExecution, CliRequest
from deepgym.exceptions import SandboxDiedError, SandboxError
from deepgym.models import Action, Environment, MultiTurnEnvironment
from deepgym.process_groups import kill_running
from deepgym.sandboxes import open_now
from deepgym.sandboxes.protocol import ExecResult
from deepgym.session import LocalBackend, SandboxBackend, Session
from deepgym.traces import load_trace
from tests.test_cli_runtime import request
from tests.test_ctrl_c import _DEEPGYM, _LONG_S, _running, _until

_ANSWER = 'def f(n): return n'
_AT_WORK = """def verify(path, test_cases_path=None):
    import time
    from pathlib import Path
    from deepgym_solution import load_solution
    if {runs_it}:
        load_solution(path).f(1)
    Path({at_work!r}).touch()
    time.sleep(600)
"""
_SCREEN = f"""
from deepgym import cli_interrupt, screen_ready, screen_runner
from deepgym.agents.completion import Reply
cli_interrupt._OWN_S = {_LONG_S}
screen_ready.lacking = lambda *_, **__: (None, None)
screen_runner.anthropic_limits = lambda *_, **__: ('model', ['high'], 1000, None)
screen_runner.anthropic_reply = lambda *_, **__: Reply(
    response={{'model': 'model'}}, text={_ANSWER!r}, stop_reason='end_turn', termination='completed'
)
"""
_ENDS = """
import atexit, threading, time
atexit.register(time.sleep, 1)  # It comes last, as a library that sends its last figures.
from pathlib import Path
from deepgym import DeepGym
from deepgym.models import Action, MultiTurnEnvironment

check = 'open("answer").close(); open("at work", "w").close(); import time; time.sleep(600)'
env = MultiTurnEnvironment(task='t', final_verifier_code=check, timeout_per_step=600)
session = DeepGym(mode='local').session(env)
session.start()
session.step(Action(action_type='write_file', path='answer', content='42'))

def score():
    session.score()
    Path('scored').touch()

threading.Thread(target=score, daemon=True).start()
while not (session._backend._dir / 'at work').exists():
    time.sleep(0.01)
"""


def _env(at_work: Path, runs_it: bool = True) -> Environment:
    """One whose verifier has run the answer, or has not yet, and goes on for ten minutes."""
    code = _AT_WORK.format(at_work=str(at_work), runs_it=runs_it)
    return Environment(task='t', verifier_code=code, verifier_mode='verify_function', timeout=600)


@pytest.mark.parametrize('runs_it', [True, False], ids=['after the answer', 'before it'])
def test_a_run_whose_judge_is_ended_has_none(
    local_dg: DeepGym, tmp_path: Path, runs_it: bool
) -> None:
    """Before the answer has run, it looks as if the verifier were broken."""
    with ThreadPoolExecutor(1) as pool:
        run = pool.submit(local_dg.run, _env(tmp_path / 'at work', runs_it), _ANSWER)
        _until((tmp_path / 'at work').exists)
        with open_now.none_starts():
            kill_running()
            with pytest.raises(SandboxError, match='interrupted'):
                run.result()


def test_a_command_of_a_local_session_is_ended_too() -> None:
    """Its thread then deletes the session's folders. If it went on, they would stay."""
    with ThreadPoolExecutor(1) as pool, closing(LocalBackend()) as session:
        run = pool.submit(session.exec, 'touch started; sleep 600', 600)
        _until((session._dir / 'started').exists)
        kill_running()
        assert run.result(_LONG_S).exit_code == -signal.SIGKILL


@pytest.mark.parametrize(
    ('command', 'verifier'),
    [
        ('touch "at work"; sleep 600', 'print(0.0)'),
        (
            'touch it',
            'open("it").close(); open("at work", "w").close(); __import__("time").sleep(600)',
        ),
    ],
    ids=['its command', 'its verifier'],
)
def test_a_step_that_is_cut_off_has_no_reward(command: str, verifier: str) -> None:
    env = MultiTurnEnvironment(task='t', step_verifier_code=verifier, timeout_per_step=600)
    with ThreadPoolExecutor(1) as pool, Session(env, LocalBackend()) as session:
        session.start()
        step = pool.submit(session.step, Action(action_type='bash', content=command))
        _until((session._backend._dir / 'at work').exists)
        with open_now.none_starts():
            kill_running()
            with pytest.raises(SandboxError, match='interrupted'):
                step.result(_LONG_S)
        assert len(session.trajectory.steps) == 1 and not session.trajectory.step_rewards
        assert session.failed_result is not None and not session.failed_result.has_verdict


def test_a_cli_run_whose_step_verifier_is_cut_off_has_none() -> None:
    class RanACli(LocalBackend, SandboxBackend):
        def check_cli(self, request: CliRequest) -> None:
            pass

        def run_cli(self, *_: object) -> CliExecution:
            self.write_file('answer', b'42')
            return CliExecution(events=(), output='done', exit_code=0)

    check = 'open("answer").close(); open("at work", "w").close(); __import__("time").sleep(600)'
    env = MultiTurnEnvironment(task='t', step_verifier_code=check, cli_provider_egress=True)
    with ThreadPoolExecutor(1) as pool, Session(env, RanACli()) as session:
        session.start()
        run = pool.submit(session.run_cli, request(), lambda _: None)
        _until((session._backend._dir / 'at work').exists)
        with open_now.none_starts():
            kill_running()
            with pytest.raises(SandboxError, match='interrupted'):
                run.result(_LONG_S)
        assert len(session.trajectory.steps) == 1 and not session.trajectory.step_rewards


def test_a_session_has_none_if_the_program_ends_meanwhile(tmp_path: Path) -> None:
    """A daemon thread of that program may go on for a moment, and write down what it gets."""
    with _running(tmp_path, _ENDS) as program:
        _, said = program.communicate(timeout=_LONG_S)
    assert program.returncode == 0, said
    assert not (tmp_path / 'scored').exists()


def test_a_session_whose_sandbox_is_deleted_has_none() -> None:
    class Deleted(LocalBackend):
        def exec(self, *args: object, **options: object) -> ExecResult:
            raise SandboxDiedError('It is gone')

    env = MultiTurnEnvironment(task='t', final_verifier_code='return 1.0')
    with Session(env, Deleted()) as session, open_now.none_starts():
        session.start()
        with pytest.raises(SandboxDiedError):
            session.step(Action(action_type='bash', content='true'))
        assert session.failed_result is not None and not session.failed_result.has_verdict
        with pytest.raises(SandboxError, match='interrupted'):
            session.score()


def test_the_trace_of_an_attempt_says_so_and_keeps_the_answer(tmp_path: Path) -> None:
    """The model's answer was paid for."""
    env = _env(tmp_path / 'at work')
    (tmp_path / 'gym.py').write_text(
        f'from deepgym.models import Environment\nenv = Environment(**{env.model_dump()!r})\n'
    )
    args = ['gym.py:env', '--agent', 'anthropic-completion', '--model', 'model', '--attempts', '1']
    args += ['--mode', 'local', '--allow-local-exec', '--skip-start-state']

    with _running(tmp_path, _SCREEN + _DEEPGYM, 'screen', *args) as process:
        _until(lambda: (tmp_path / 'at work').exists() or process.poll() is not None)
        os.killpg(process.pid, signal.SIGINT)
        _, said = process.communicate(timeout=_LONG_S)

    assert process.returncode == 130, said
    [trace] = map(load_trace, (tmp_path / '.deepgym/traces').glob('*.jsonl'))
    assert trace.result is not None and not trace.result.has_verdict
    assert trace.result.output == 'The command was interrupted'
    assert trace.steps[0].action.content == _ANSWER
