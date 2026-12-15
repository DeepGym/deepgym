"""The verl GRPO example: its rows and configs drive a real local episode, with verl stood
in, and run.sh stops without its sandbox key."""

import asyncio
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from deepgym.models import Environment
from deepgym.registry import load_environment
from deepgym.session_env import SOLUTION_FILE, as_session_env
from tests.test_integrations_verl_tool import verl  # noqa: F401 - the stand-in verl

EXAMPLE = Path(__file__).parents[1] / 'examples' / 'verl_grpo'
NAME = 'coin_change'
LOOPS = ['deepgym_train', 'deepgym_validation']
# Right only where no coins make the amount: some cases pass, not all.
PARTIAL = 'def coin_change(coins, amount):\n    return -1\n'


def _make_data() -> types.ModuleType:
    """Load the example's make_data.py, which is a script, not a package module."""
    spec = importlib.util.spec_from_file_location('make_data', EXAMPLE / 'make_data.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rows_carry_the_session_task_and_the_environment() -> None:
    rows = _make_data().session_rows([NAME, 'two_sum'], 'deepgym_validation')

    assert [row['extra_info']['index'] for row in rows] == [0, 1]
    assert rows[0]['agent_name'] == 'deepgym_validation'
    assert [message['role'] for message in rows[0]['prompt']] == ['system', 'user']
    assert rows[0]['prompt'][1]['content'] == as_session_env(load_environment(NAME)).task
    assert rows[0]['extra_info']['tools_kwargs'] == {
        'computer': {'create_kwargs': {'environment': NAME}}
    }


def test_split_rows_give_each_split_its_loop() -> None:
    train, validation = _make_data().split_rows([NAME], ['two_sum'])

    assert [row['agent_name'] for row in train] == ['deepgym_train']
    assert [row['agent_name'] for row in validation] == ['deepgym_validation']


def test_a_name_in_both_splits_is_refused() -> None:
    with pytest.raises(ValueError, match="both.*'two_sum'"):
        _make_data().split_rows([NAME, 'two_sum'], ['two_sum'])


def test_main_writes_each_split_to_its_file(monkeypatch: pytest.MonkeyPatch) -> None:
    written: dict[str, list[str]] = {}

    def frame(rows: list[dict]) -> types.SimpleNamespace:
        names = [row['data_source'] for row in rows]
        return types.SimpleNamespace(to_parquet=lambda path: written.update({path: names}))

    monkeypatch.setitem(sys.modules, 'pandas', types.SimpleNamespace(DataFrame=frame))
    monkeypatch.setattr(sys, 'argv', ['make_data.py', '--train', NAME, '--val', 'two_sum'])

    _make_data().main()

    assert written == {'train.parquet': [NAME], 'val.parquet': ['two_sum']}


def _partial_credit(name: str, variant: int = 0) -> Environment:
    """*name* scored by the share of cases it passes, as MBPP's verifiers score."""
    env = load_environment(name, variant)
    assert isinstance(env, Environment) and env.verifier_path is not None
    code = env.verifier_path.read_text(encoding='utf-8')
    all_or_nothing = 'score = 1.0 if passed == total else 0.0'
    assert code.count(all_or_nothing) == 1
    code = code.replace(all_or_nothing, 'score = passed / total')
    return env.model_copy(update={'verifier_code': code, 'verifier_path': None})


def _episode(
    stand_in: types.ModuleType, loop: str, answer: str, *, click_first: bool = False
) -> types.SimpleNamespace:
    """Run one episode of *loop* on the example's configs, through the stand-in verl's
    loop and tool: a ``click`` first if *click_first* (a coding session refuses it), then
    write *answer* and call ``done``."""
    (spec,) = yaml.safe_load((EXAMPLE / 'tools.yaml').read_text(encoding='utf-8'))['tools']
    entries = yaml.safe_load((EXAMPLE / 'agent_loops.yaml').read_text(encoding='utf-8'))
    kwargs = next(entry for entry in entries if entry.pop('name') == loop)
    assert spec['class_name'] == 'deepgym.integrations.verl_tool.DeepGymSessionTool'
    assert kwargs.pop('_target_') == 'deepgym.integrations.verl_tool.DeepGymAgentLoop'
    schema = spec['tool_schema']
    offered = schema['function']['parameters']['properties']['action_type']['enum']
    assert set(offered) <= as_session_env(load_environment(NAME)).allowed_actions

    tool = stand_in.DeepGymSessionTool(
        {**spec['config'], 'mode': 'local'}, stand_in.OpenAIFunctionToolSchema(**schema)
    )
    calls = [
        *([{'action_type': 'click', 'x': 1, 'y': 1}] if click_first else []),
        {'action_type': 'write_file', 'path': SOLUTION_FILE, 'content': answer},
        {'action_type': 'done'},
    ]
    agent = stand_in.DeepGymAgentLoop([tool], calls, **kwargs)
    row = _make_data().session_rows([NAME], loop)[0]
    return asyncio.run(agent.run({}, tools_kwargs=row['extra_info']['tools_kwargs']))


@pytest.fixture
def stand_in(verl: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:  # noqa: F811
    """The stand-in verl, loading real environments."""
    monkeypatch.setattr(verl, 'load_environment', load_environment)
    return verl


@pytest.mark.parametrize('loop', LOOPS)
def test_the_reference_answer_earns_one(stand_in: types.ModuleType, loop: str) -> None:
    reference = as_session_env(load_environment(NAME)).reference_actions[0].content

    assert _episode(stand_in, loop, reference).reward_score == 1.0


@pytest.mark.parametrize('loop', LOOPS)
def test_a_partial_answer_earns_nothing(
    stand_in: types.ModuleType, monkeypatch: pytest.MonkeyPatch, loop: str
) -> None:
    monkeypatch.setattr(stand_in, 'load_environment', _partial_credit)

    output = _episode(stand_in, loop, PARTIAL)

    assert output.reward_score == 0.0
    assert 0 < output.extra_fields['reward_extra_info']['score'] < 1


@pytest.mark.parametrize(('loop', 'reward'), [('deepgym_train', 0.0), ('deepgym_validation', 1.0)])
def test_only_training_ends_at_an_invalid_action(
    stand_in: types.ModuleType, loop: str, reward: float
) -> None:
    reference = as_session_env(load_environment(NAME)).reference_actions[0].content

    output = _episode(stand_in, loop, reference, click_first=True)

    assert output.reward_score == reward
    assert output.extra_fields['reward_extra_info']['invalid_actions'] == 1


def _run_sh(
    tmp_path: Path, key: str | None
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run run.sh with only these variables (never the host's) and a stand-in python3 that
    writes down its arguments: the run, and the trainer's settings if training started."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    stand_in = bin_dir / 'python3'
    stand_in.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$PWD/trained"\n', encoding='utf-8')
    stand_in.chmod(0o755)
    env = {'PATH': f'{bin_dir}{os.pathsep}{os.environ["PATH"]}', 'HOME': str(tmp_path)}
    if key is not None:
        env['E2B_API_KEY'] = key

    run = subprocess.run(
        ['bash', str(EXAMPLE / 'run.sh')], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    trained = tmp_path / 'trained'
    lines = trained.read_text(encoding='utf-8').splitlines() if trained.exists() else []
    return run, dict(line.split('=', 1) for line in lines if '=' in line)


@pytest.mark.parametrize('key', [None, ''])
def test_run_sh_stops_without_the_e2b_key(tmp_path: Path, key: str | None) -> None:
    """Without the key every episode gets no verdict, so training must not start."""
    run, settings = _run_sh(tmp_path, key)

    assert run.returncode != 0 and not settings
    assert 'E2B_API_KEY' in run.stderr


def test_run_sh_trains_on_the_mbpp_split(tmp_path: Path) -> None:
    make_data = _make_data()

    run, settings = _run_sh(tmp_path, 'stand-in-key')

    assert run.returncode == 0, run.stderr
    assert 'stand-in-key' not in run.stdout + run.stderr
    files = {key: Path(settings[f'data.{key}_files']).resolve() for key in ('train', 'val')}
    assert files == {
        'train': (tmp_path / 'train.parquet').resolve(),
        'val': (tmp_path / 'val.parquet').resolve(),
    }
    # verl divides by the training rows' whole batches, so one batch at least.
    assert int(settings['data.train_batch_size']) <= len(make_data.MBPP_TRAIN)
    assert make_data.MBPP_VALIDATION and not (
        set(make_data.MBPP_TRAIN) & set(make_data.MBPP_VALIDATION)
    )
