"""The verl GRPO example: its rows and configs drive a real local episode, with verl stood
in, and run.sh stops without its sandbox key."""

import asyncio
import importlib.util
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from deepgym.models import Environment
from deepgym.registry import left_out, load_environment
from deepgym.session_env import SOLUTION_FILE, as_session_env
from tests.test_integrations_verl_tool import verl  # noqa: F401 - the stand-in verl

EXAMPLE = Path(__file__).parents[1] / 'examples' / 'verl_grpo'
NAME = 'coin_change'
LOOPS = ['deepgym_train', 'deepgym_validation']
# Right only where no coins make the amount: some cases pass, not all.
PARTIAL = 'def coin_change(coins, amount):\n    return -1\n'
# What the model is told, word for word: how to act, and nothing of the tests but that
# they exist.
SYSTEM_PROMPT = (
    'You solve Python programming tasks in a Linux sandbox through the `computer` tool. '
    'Each call does one action: `bash` runs the shell command in `content`, `write_file` '
    'writes `content` to the file at `path`, and `done` ends the episode. Your working '
    'directory starts empty. Write your solution to `solution.py`, test it if you like, '
    'then call `done`. Hidden tests grade `solution.py` after you call `done`.'
)
MODEL_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'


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
    assert rows[0]['prompt'][0]['content'] == SYSTEM_PROMPT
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


# A stand-in python3: given -c, it writes down the code and its arguments and prints a
# model folder; otherwise it writes down the trainer's arguments.
_PYTHON3 = """#!/bin/sh
if [ "$1" = -c ]; then
    printf '%s' "$2" > "$PWD/download.py"
    shift 2
    printf '%s\\n' "$@" > "$PWD/downloaded"
    echo "$PWD/model"
else
    printf '%s\\n' "$@" > "$PWD/trained"
fi
"""


def _run_sh(
    tmp_path: Path, key: str | None, tools: str | None = None, model_path: str | None = None
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run run.sh with only these variables (never the host's) and a stand-in python3 that
    writes down its arguments: the run, and the trainer's settings if training started.
    *tools* replaces tools.yaml, in a copy of the example; *model_path* sets MODEL_PATH."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    stand_in = bin_dir / 'python3'
    stand_in.write_text(_PYTHON3, encoding='utf-8')
    stand_in.chmod(0o755)
    env = {'PATH': f'{bin_dir}{os.pathsep}{os.environ["PATH"]}', 'HOME': str(tmp_path)}
    if key is not None:
        env['E2B_API_KEY'] = key
    if model_path is not None:
        env['MODEL_PATH'] = model_path
    example = EXAMPLE
    if tools is not None:
        example = Path(shutil.copytree(EXAMPLE, tmp_path / 'example'))
        (example / 'tools.yaml').write_bytes(tools.encode())

    run = subprocess.run(
        ['bash', str(example / 'run.sh')], cwd=tmp_path, env=env, capture_output=True, text=True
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


@pytest.mark.parametrize(
    ('mode', 'crlf', 'needs_key'),
    [
        ('mode: "e2b"', False, True),
        ("mode: 'e2b'  # the default", False, True),
        ('mode: e2b', True, True),
        ('mode: e2b # on E2B', True, True),
        ('mode: daytona', False, False),
    ],
)
def test_the_key_check_reads_any_spelling_of_e2b(
    tmp_path: Path, mode: str, crlf: bool, needs_key: bool
) -> None:
    tools = (EXAMPLE / 'tools.yaml').read_text(encoding='utf-8')
    assert tools.count('mode: e2b\n') == 1
    tools = tools.replace('mode: e2b\n', f'{mode}\n')

    run, settings = _run_sh(tmp_path, None, tools.replace('\n', '\r\n') if crlf else tools)

    assert (run.returncode != 0, 'E2B_API_KEY' in run.stderr) == (needs_key, needs_key)
    assert bool(settings) is not needs_key


def test_run_sh_trains_on_the_mbpp_split(tmp_path: Path) -> None:
    make_data = _make_data()
    # A file that a bare [console] would match, as a glob, in the folder run.sh runs from.
    (tmp_path / 'trainer.logger=c').touch()

    run, settings = _run_sh(tmp_path, 'stand-in-key')

    assert run.returncode == 0, run.stderr
    assert 'stand-in-key' not in run.stdout + run.stderr
    assert settings['trainer.logger'] == '[console]'
    rollout = 'actor_rollout_ref.rollout'
    assert {
        Path(settings[f'{rollout}.multi_turn.tool_config_path']).resolve(),
        Path(settings[f'{rollout}.agent.agent_loop_config_path']).resolve(),
    } == {(EXAMPLE / 'tools.yaml').resolve(), (EXAMPLE / 'agent_loops.yaml').resolve()}
    assert settings[f'{rollout}.agent.agent_loop_config_path'].endswith('/agent_loops.yaml')
    files = {key: Path(settings[f'data.{key}_files']).resolve() for key in ('train', 'val')}
    assert files == {
        'train': (tmp_path / 'train.parquet').resolve(),
        'val': (tmp_path / 'val.parquet').resolve(),
    }
    # verl divides by the training rows' whole batches, so one batch at least.
    assert int(settings['data.train_batch_size']) <= len(make_data.MBPP_TRAIN)
    names = {*make_data.MBPP_TRAIN, *make_data.MBPP_VALIDATION}
    assert make_data.MBPP_VALIDATION
    assert len(names) == len(make_data.MBPP_TRAIN) + len(make_data.MBPP_VALIDATION) == 499
    assert not any(map(left_out, names))  # Each is there after the import.


def test_run_sh_trains_the_model_at_a_fixed_revision(tmp_path: Path) -> None:
    run, settings = _run_sh(tmp_path, 'stand-in-key')

    assert run.returncode == 0, run.stderr
    assert settings['actor_rollout_ref.model.path'] == f'{tmp_path}/model'
    downloaded = (tmp_path / 'downloaded').read_text(encoding='utf-8').split()
    assert downloaded == ['Qwen/Qwen3.5-0.8B', MODEL_REVISION]
    # The download code itself, run on a stand-in huggingface_hub.
    hub = tmp_path / 'hub'
    hub.mkdir()
    (hub / 'huggingface_hub.py').write_text(
        'def snapshot_download(repo_id, *, revision):\n    return f"{repo_id}@{revision}"\n',
        encoding='utf-8',
    )
    code = (tmp_path / 'download.py').read_text(encoding='utf-8')
    printed = subprocess.run(
        [sys.executable, '-c', code, *downloaded],
        env={'PYTHONPATH': str(hub)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert printed.stdout == f'Qwen/Qwen3.5-0.8B@{MODEL_REVISION}\n'


def test_model_path_overrides_the_pinned_model(tmp_path: Path) -> None:
    run, settings = _run_sh(tmp_path, 'stand-in-key', model_path='/models/mine')

    assert run.returncode == 0, run.stderr
    assert settings['actor_rollout_ref.model.path'] == '/models/mine'
    assert not (tmp_path / 'downloaded').exists()
