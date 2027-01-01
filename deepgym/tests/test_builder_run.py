"""``deepgym run`` in a build: the host runs one answer for the agent, as it runs the checks of
``deepgym qa``, and that is no check of the gym."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from deepgym.factory.builder_preview import PREVIEW_DIR, preview_channel, request_run
from deepgym.models import CaseResult, RunResult
from tests import checks_stand_in, test_builder
from tests.build_records import WAIT_SECONDS, until
from tests.checks_stand_in import GYM, QA, Step, asks, takes
from tests.resume_stand_in import Claude
from tests.test_builder_preview import gym
from tests.test_builder_unread_check import _asked, _cut_off, _Gate, _turn, waiting
from tests.test_factory import _cli

__all__ = ['gym', 'waiting']  # Bound here so pytest finds them.
source = test_builder.source
claude_fixture, gate = checks_stand_in.claude_fixture, checks_stand_in.gate
claude, qa = checks_stand_in.claude, checks_stand_in.qa
pytestmark = test_builder.pytestmark  # The host's CLI homes are the test's, as there.

ANSWER = 'def f():\r\n    return "é", \'\\n\'  # \ud83d\n'
RESULT = RunResult(
    **{'score': 0.5, 'passed': False, 'output': 'half of it', 'stderr': 'a word', 'exit_code': 0},
    **{'execution_time_ms': 12.5, 'sandbox_id': 'box', 'reward_components': {'cases': 0.5}},
    **{'metrics': {'seen': [1]}, 'seed': 3, 'error_type': 'solution_error'},
    cases=[CaseResult(id='a', passed=False, error='why')],
)


def test_the_host_runs_the_whole_answer_on_a_copy_of_its_own(tmp_path: Path, gym: Path) -> None:
    def run(copy: Path, answer: str) -> RunResult:
        assert copy.name == gym.name and not copy.is_relative_to(tmp_path)
        assert [(file.name, file.read_text()) for file in copy.iterdir()] == [
            ('task.md', 'the task')
        ]
        assert answer == ANSWER
        return RESULT

    with preview_channel(tmp_path, 'docker', run=run) as channel:
        assert request_run(Path(channel), gym, ANSWER) == RESULT


def test_a_script_gets_json_alone_and_the_home_stays_as_it_is(
    tmp_path: Path, gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    with preview_channel(tmp_path, 'docker', run=Mock(return_value=RESULT)) as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', 'x', '--json') == 1
    out, err = capsys.readouterr()
    assert (json.loads(out), err) == (RESULT.model_dump(mode='json'), '')
    assert not Path(tmp_path, 'home').exists()


def test_its_time_is_that_of_the_answer_alone(
    tmp_path: Path, gym: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    result = RESULT.model_copy(update={'execution_time_ms': 90_000.0})
    with preview_channel(tmp_path, 'docker', run=Mock(return_value=result)) as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', 'x') == 1
    assert re.search(r'Time: +90\.00s', capsys.readouterr().out)


def test_each_of_several_at_once_gets_its_own(tmp_path: Path, gym: Path) -> None:
    def run(_: Path, answer: str) -> RunResult:
        return RESULT.model_copy(update={'output': answer})

    answers = [f'answer {number}' for number in range(6)]
    with ThreadPoolExecutor() as pool, preview_channel(tmp_path, 'docker', run=run) as channel:
        got = pool.map(lambda answer: request_run(Path(channel), gym, answer).output, answers)
        assert list(got) == answers


def _runs(channel: str, gym: Path) -> RunResult:
    return request_run(Path(channel), gym, ANSWER)


def test_it_takes_no_report_of_a_check_away(tmp_path: Path, gym: Path) -> None:
    """Not one that nobody has read, nor from a command that has waited for the same check."""
    gate, began = _Gate(), time.monotonic_ns()
    with preview_channel(tmp_path, 'docker', gate=gate, run=Mock(return_value=RESULT)) as channel:
        _cut_off(channel, gym)
        assert [_runs(channel, gym), _runs(channel, gym)] == [RESULT, RESULT]
        assert _asked(channel, gym) == 'check 1'
        _runs(channel, gym)
        _cut_off(channel, gym, f'/{began}')
        assert gate.checks == 1
        _runs(channel, gym)
        assert _asked(channel, gym) == 'check 2'


def test_who_waits_for_a_run_gets_a_check_of_its_own(
    tmp_path: Path, gym: Path, waiting: threading.Semaphore
) -> None:
    may_end, runs = threading.Event(), Mock(return_value=RESULT)
    runs.side_effect = lambda *_: may_end.wait(WAIT_SECONDS) and RESULT
    with (
        ThreadPoolExecutor() as pool,
        preview_channel(tmp_path, 'docker', gate=_Gate(), run=runs) as channel,
    ):
        assert _asked(channel, gym) == 'check 1'
        with _turn(channel):  # So the run waits for its turn too.
            run = pool.submit(_runs, channel, gym)
            assert waiting.acquire(timeout=WAIT_SECONDS)
        until(lambda: runs.called)
        check = pool.submit(_asked, channel, gym)
        assert waiting.acquire(timeout=WAIT_SECONDS)
        may_end.set()
        assert run.result(WAIT_SECONDS) == RESULT
        assert check.result(WAIT_SECONDS) == 'check 2'


def test_it_comes_after_a_check_that_still_runs(tmp_path: Path, gym: Path) -> None:
    gate, run = _Gate(), Mock(return_value=RESULT)
    gate.may_end.clear()
    with (
        ThreadPoolExecutor() as pool,
        preview_channel(tmp_path, 'docker', gate=gate, run=run) as channel,
    ):
        request = Path(channel, 'request')
        request.symlink_to(f'{uuid4().hex}/docker/{gym.name}')  # Of a command that is cut off.
        until(lambda: gate.checks)
        request.unlink()
        result = pool.submit(_runs, channel, gym)
        until(request.is_symlink)
        assert not run.called
        gate.may_end.set()
        assert result.result(WAIT_SECONDS) == RESULT
        assert _asked(channel, gym) == 'check 1'


@pytest.mark.parametrize(
    ('asked', 'why'),
    [('run/task', 'answer.json'), ('run/..', 'direct child'), ('docker/../soon', 'direct child')],
)
def test_the_host_looks_at_each_request_itself(
    asked: str, why: str, tmp_path: Path, gym: Path
) -> None:
    """It reads no file through a link, takes a gym alone, and goes on after any other word."""
    (tmp_path / 'outside.json').write_text('"private"')
    run = Mock(return_value=RESULT)
    with preview_channel(tmp_path, 'docker', run=run) as channel:
        Path(channel, 'answer.json').symlink_to(tmp_path / 'outside.json')
        Path(channel, 'request').symlink_to(f'{"0" * 32}/{asked}')
        reply = Path(channel, 'reply')
        until(lambda: reply.read_bytes().startswith(b'0' * 32))
        assert why in json.loads(reply.read_bytes()[32:])['error']
    run.assert_not_called()


@pytest.mark.parametrize(
    ('place', 'why'),
    [
        ('.', 'direct child'),
        ('envs/task/../task', 'direct child'),
        ('envs/none', 'No such file'),
        ('envs/cloned', 'looks like Git metadata'),
    ],
)
def test_it_takes_a_gym_of_the_workspace_alone(
    place: str, why: str, tmp_path: Path, gym: Path
) -> None:
    run, cloned = Mock(return_value=RESULT), tmp_path / 'envs' / 'cloned'
    cloned.mkdir()
    (cloned / 'HEAD').touch()
    with (
        preview_channel(tmp_path, 'docker', run=run) as channel,
        pytest.raises(ValueError, match=why),
    ):
        request_run(Path(channel), tmp_path / place, ANSWER)
    run.assert_not_called()


def test_an_error_of_the_provider_stays_with_the_host(tmp_path: Path, gym: Path) -> None:
    run = Mock(side_effect=RuntimeError('with a key in it'))
    with (
        preview_channel(tmp_path, 'docker', run=run) as channel,
        pytest.raises(ValueError, match=r'^Preview QA could not run \(RuntimeError\)$'),
    ):
        request_run(Path(channel), gym, ANSWER)


@pytest.mark.parametrize(
    'more',
    [['--timeout', '5'], ['--snapshot', 'mine'], ['--task', 'x'], ['--verifier', 'x']],
)
def test_nothing_else_of_the_command_works_there(
    more: list[str],
    tmp_path: Path,
    gym: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = Mock(return_value=RESULT)
    with preview_channel(tmp_path, 'docker', run=run) as channel:
        monkeypatch.setenv('DEEPGYM_BUILD_CHANNEL', channel)
        assert _cli('run', str(gym), '--solution', 'x', *more) == 2
        assert _cli('run', '--solution', 'x', *more) == 2
        assert _cli('run', '--solution', 'x') == 2
    run.assert_not_called()
    told = 'To try one answer, use deepgym run envs/NAME --solution FILE.\n'
    assert capsys.readouterr().err.count(told) == 3


def _tries(workspace: Path) -> RunResult:
    return request_run(workspace / PREVIEW_DIR, workspace / GYM, ANSWER)


@pytest.mark.parametrize('steps', [[asks, _tries], [_tries, asks], [_tries]])
def test_it_is_no_check_of_the_gym(
    steps: list[Step], claude: Claude, qa: QA, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last one still runs if the agent has asked for none, and only then."""
    client = Mock()
    client.return_value.run.return_value = RESULT
    monkeypatch.setattr('deepgym.factory.builder_run.qa_client', client)
    claude.works = [takes(claude, *steps)]

    assert claude.built('--image', 'mine') == 0

    assert len(qa.ran) == 1
    client.assert_called_once_with('docker')
    (env, answer), _ = client.return_value.run.call_args
    assert (env.name, env.image, answer) == ('pass_at_k', 'mine', ANSWER)
    guide = (claude.out / 'CLAUDE.md').read_text()
    assert '`deepgym run envs/NAME --solution FILE`' in guide
