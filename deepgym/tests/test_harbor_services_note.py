"""Offline tests that E2B runs apart from the services of the image: the import, run and screen say
so when the tests name localhost, and ``deepgym check`` when the reference gets no full marks."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment, check_cli
from deepgym.harbor.settings import SERVICES_OUT_OF_REACH, TaskSettings
from deepgym.qa.report import QACheck, QAStatus
from tests.harbor_grade_support import E2B, e2b_fixture, stub_registry  # noqa: F401
from tests.test_harbor_task_config import task_folder

IMAGE = '[environment]\ndocker_image = "python:stable"\n'
OFFLINE = IMAGE + '[verifier]\nnetwork_mode = "no-network"\n'
DECLARED = 'artifacts = ["out"]\n' + OFFLINE


ASKS = {'tests/test.sh': 'curl localhost:8080\n'}


def _env(tmp_path: Path, config: str, files: dict[str, str] = ASKS) -> HarborEnvironment:
    folder = task_folder(tmp_path / 'task', config)
    for name, text in files.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(text)
    return HarborEnvironment.from_dir(folder)


def _warned(env: HarborEnvironment) -> bool:
    return TaskSettings.from_task(env.harbor_task).lines().count(SERVICES_OUT_OF_REACH) == 1


@pytest.mark.parametrize(
    ('config', 'apart'),
    [
        (OFFLINE, True),
        (IMAGE + 'allow_internet = false\n', True),
        ('artifacts = []\n' + OFFLINE, True),
        (IMAGE, False),
        (DECLARED, False),
        (OFFLINE + 'environment_mode = "separate"\n', False),
        (OFFLINE + '[verifier.environment]\ndocker_image = "python:stable"\n', False),
        (OFFLINE + '[verifier.environment]\ncpus = 4\n', False),
    ],
)
def test_it_warns_where_the_grader_resumes_the_agents_machine_offline(
    e2b: E2B, tmp_path: Path, config: str, apart: bool
) -> None:
    env = _env(tmp_path, config)
    *_, resumed = env.phases(DeepGym(mode='e2b'))
    assert (resumed and env.harbor_task.verifier_network == 'no-network') is apart
    assert _warned(env) is apart


def test_it_does_not_warn_for_a_verifier_with_a_dockerfile_or_an_allowlist(tmp_path: Path) -> None:
    dockerfile = {'tests/Dockerfile': 'FROM python:stable\n'}
    assert not _warned(_env(tmp_path / 'image', OFFLINE, ASKS | dockerfile))
    allowlist = IMAGE + '[verifier]\nnetwork_mode = "allowlist"\n'  # E2B refuses such a task.
    assert not _warned(_env(tmp_path / 'allowlist', allowlist))


@pytest.mark.parametrize(
    ('files', 'warned'),
    [
        (ASKS, True),
        ({'tests/test_api.py': "connect('127.0.0.1', 5432)\n"}, True),
        ({'tests/test.sh': 'cmp /app/out.txt /tests/out.txt\n'}, False),
        ({'solution/solve.sh': 'curl localhost:8080 > out.txt\n'}, False),
    ],
)
def test_it_warns_only_if_a_test_names_localhost(
    tmp_path: Path, files: dict[str, str], warned: bool
) -> None:
    assert _warned(_env(tmp_path, OFFLINE, files)) is warned


@pytest.mark.parametrize(
    ('config', 'reference', 'warned'),
    [
        (OFFLINE, 'fail', True),
        (OFFLINE, 'inconclusive', True),
        (OFFLINE, 'pass', False),
        (DECLARED, 'fail', False),
    ],
)
def test_a_check_warns_under_a_reference_without_full_marks(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: str,
    reference: QAStatus,
    warned: bool,
) -> None:
    env = _env(tmp_path, config, {'tests/test.sh': 'python3 /tests/ask_redis.py\n'})
    checks = [
        QACheck(name='reference_passes', status=reference, details='score 0.00', score=0),
        QACheck(name='empty_fails', status='fail', details='score 0.50', score=0.5),
    ]
    monkeypatch.setattr(check_cli, 'check_task', lambda *_: list(checks))

    check_cli.run(env.harbor_task.path, tmp_path / 'logs')

    lines = capsys.readouterr().out.splitlines()
    said = [line for line in lines if line.startswith('  ') and 'approval:' not in line]
    failed = [] if reference == 'pass' else ['  reference_passes: score 0.00']
    warning = [f'  {SERVICES_OUT_OF_REACH}'] if warned else []
    assert said == [*failed, *warning, '  empty_fails: score 0.50']
