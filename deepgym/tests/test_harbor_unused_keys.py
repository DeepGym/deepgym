"""What Harbor follows in a task and DeepGym doesn't: named, so that nobody takes such a task's
score for Harbor's."""

import json
from pathlib import Path

import pytest

from deepgym.harbor import HarborTask
from deepgym.harbor.settings import TaskSettings, ignored_keys
from deepgym.harbor.task import read_config
from deepgym.harbor.task_keys import unused_keys
from tests.test_harbor import _cli
from tests.test_harbor_task_config import task_folder

IMAGE = '[environment]\ndocker_image = "fixture"\n'
COMPOSE = 'environment/docker-compose.yaml'


def _warning(name: str) -> str:
    return f"warning: DeepGym doesn't use {name}, which can change the score"


def _unused(folder: Path, written: str) -> list[str]:
    (folder / 'task.toml').write_text(written)
    return unused_keys(read_config(folder))


def _with_compose(folder: Path) -> Path:
    (folder / COMPOSE).parent.mkdir()
    (folder / COMPOSE).write_text('services: {}\n')
    return folder


@pytest.mark.parametrize(
    ('written', 'key'),
    [
        ('[environment.env]\nMODE = "x"', 'environment.env'),
        ('[environment.healthcheck]\ncommand = "true"', 'environment.healthcheck'),
        ('[environment]\ngpus = 1', 'environment.gpus'),
        ('[environment.tpu]\ntype = "x"', 'environment.tpu'),
        ('[[environment.mcp_servers]]\nname = "x"', 'environment.mcp_servers'),
        ('[environment]\nskills_dir = "/skills"', 'environment.skills_dir'),
        ('[environment]\nallowed_hosts = ["x"]', 'environment.allowed_hosts'),
        ('[agent]\nallowed_hosts = ["x"]', 'agent.allowed_hosts'),
        ('[solution.env]\nMODE = "x"', 'solution.env'),
        ('[verifier]\nuser = "app"', 'verifier.user'),
        ('[verifier]\nallowed_hosts = ["x"]', 'verifier.allowed_hosts'),
        ('[verifier.environment.env]\nMODE = "x"', 'verifier.environment.env'),
        ('[verifier.environment.healthcheck]\ncommand = "x"', 'verifier.environment.healthcheck'),
        ('[verifier.environment]\ngpus = 1', 'verifier.environment.gpus'),
        ('[verifier.environment.tpu]\ntype = "x"', 'verifier.environment.tpu'),
        ('[verifier.environment]\nallowed_hosts = ["x"]', 'verifier.environment.allowed_hosts'),
    ],
)
def test_each_is_named_where_it_holds_something(tmp_path: Path, written: str, key: str) -> None:
    assert _unused(tmp_path, written) == [key]


@pytest.mark.parametrize(
    'written',
    [
        '',
        '[environment]\nenv = {}\ngpus = 0\nmcp_servers = []\nskills_dir = ""',
        '[agent]\nallowed_hosts = []\nuser = "app"',
        '[verifier]\nuser = "root"',
        '[verifier]\nuser = 0',
        # DeepGym follows these, or they change no score.
        '[environment]\nbuild_timeout_sec = 9\ncpus = 2\nmemory_mb = 2048\nstorage_mb = 4096',
        '[verifier]\ntimeout_sec = 9\n[verifier.env]\nMODE = "x"',
        '[[verifier.collect]]\ncommand = "true"',
    ],
)
def test_nothing_else_is(tmp_path: Path, written: str) -> None:
    assert _unused(tmp_path, written) == []


def test_import_warns_of_each_and_the_report_lists_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = f'{IMAGE}gpus = 1\n[agent]\nnetwork_mode = "public"\n'
    folder = _with_compose(task_folder(tmp_path / 'served', config))
    assert _cli('harbor', 'import', str(tmp_path)) == 0
    warnings = [line.strip() for line in capsys.readouterr().out.splitlines() if 'warning' in line]
    assert warnings == [_warning('environment.gpus'), _warning(COMPOSE)]
    settings = TaskSettings.from_task(HarborTask.from_dir(folder))
    assert json.loads(settings.model_dump_json())['unused'] == ['environment.gpus', COMPOSE]


def test_a_whole_set_has_one_warning_for_each(tmp_path: Path) -> None:
    folders = {
        name: task_folder(tmp_path / name, IMAGE + more)
        for name, more in (('one', 'gpus = 1\n'), ('two', 'gpus = 2\n'), ('three', ''))
    }
    _with_compose(folders['three'])
    assert ignored_keys(folders) == [
        f'{_warning("environment.gpus")} (one, two)',
        f'{_warning(COMPOSE)} (three)',
    ]
