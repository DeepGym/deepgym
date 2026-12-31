"""Execution evidence for designated multi-turn shortcuts."""

from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.models import SCORE_TOLERANCE, Action, MultiTurnEnvironment
from deepgym.qa import shortcut_baseline, shortcut_check
from deepgym.qa.checks import replay_episode, replay_problem
from deepgym.qa.controls import controls_check
from deepgym.qa.outage import QAClient
from deepgym.registry import load_environment_dir, parse_actions
from tests.http_app import App, app_env


@pytest.mark.parametrize(
    ('first', 'second', 'rewards', 'status'),
    [
        ('0.25', '0.25', [0.25, 0.25], 'fail'),
        ('0', '0.25', [0.0, 0.25], 'fail'),
        (str(SCORE_TOLERANCE), str(SCORE_TOLERANCE), [SCORE_TOLERANCE] * 2, 'pass'),
        ('0', '"ungraded"', [0.0], 'inconclusive'),
        ('0.25', '"ungraded"', [0.25], 'fail'),
    ],
)
def test_must_zero_checks_each_judged_step_reward(
    tmp_path: Path, local_dg: DeepGym, first: str, second: str, rewards: list[float], status: str
) -> None:
    folder = scaffold('env', 'multi-turn', tmp_path)
    env = load_environment_dir(folder)
    assert isinstance(env, MultiTurnEnvironment)
    verifier = f'import os\nprint({first} if os.environ["STEP_NUMBER"] == "1" else {second})'
    env = env.model_copy(update={'step_verifier_code': verifier})
    control = folder / 'controls/must_zero/input_length.json'
    actions = parse_actions(control.read_text())
    starting = shortcut_baseline(env, local_dg, folder)
    trajectory, result = replay_episode(env, actions, local_dg)

    assert trajectory is not None and trajectory.step_rewards == rewards
    assert trajectory.total_reward == sum(rewards)
    assert result.score == 0 and result.has_verdict == (len(rewards) == 2)
    direct = shortcut_check(control.name, actions, result, starting=starting, trajectory=trajectory)
    gate = controls_check(env, folder, QAClient(local_dg), runs=2, require_must_zero=True)
    assert gate is not None
    assert (direct.status, gate.status) == (status, status)
    if status == 'fail':
        paid_step = rewards.index(0.25) + 1
        assert f'step {paid_step} earned reward (0.25)' in direct.details
        assert direct.details in gate.details


def test_command_uses_its_own_exit_code_and_allows_the_appended_done(local_dg: DeepGym) -> None:
    env = MultiTurnEnvironment(
        task='write the answer',
        final_verifier_code=(
            'print(\'{"schema_version":"1.0","score":0,"passed":false}\')\nraise SystemExit(1)'
        ),
    )
    actions = [
        Action(action_type='write_file', path='answer', content='wrong'),
        Action(action_type='bash', content='echo "exited 1"'),
    ]
    trajectory, result = replay_episode(env, actions, local_dg)
    assert result.has_verdict and result.score == 0, result.output
    assert trajectory is not None and trajectory.steps[-1][1].action_type == 'done'
    assert replay_problem(actions, trajectory) is None


@pytest.mark.parametrize(
    ('path', 'problem'),
    [('/rest/done', None), ('/rest/file/absent', 'status 404'), ('/rest/partial', 'exit code 1')],
)
def test_tool_evidence_uses_the_observed_http_response(
    app: App, local_dg: DeepGym, path: str, problem: str | None
) -> None:
    actions = [
        Action(action_type='tool', tool='tracker', arguments={'method': 'GET', 'path': path})
    ]
    trajectory, _ = replay_episode(app_env(app.url), actions, local_dg)
    reason = replay_problem(actions, trajectory)
    if problem is None:
        assert reason is None
    else:
        assert reason and problem in reason


def test_a_tool_record_nested_too_deep_to_read_shows_no_response(
    app: App, local_dg: DeepGym
) -> None:
    arguments = {'method': 'GET', 'path': '/rest/done'}
    actions = [Action(action_type='tool', tool='tracker', arguments=arguments)]
    trajectory, _ = replay_episode(app_env(app.url), actions, local_dg)
    assert trajectory is not None and replay_problem(actions, trajectory) is None
    first, (after, done) = trajectory.steps
    deep = after.model_copy(update={'content': '[' * 1_000_000 + ']' * 1_000_000})
    trajectory = trajectory.model_copy(update={'steps': [first, (deep, done)]})

    assert replay_problem(actions, trajectory) == 'replay step 1 has no HTTP response'
