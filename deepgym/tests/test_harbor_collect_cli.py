"""Collect hooks in a CLI session: they run when the CLI has ended, before its files are taken."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.agents import CodexAgent
from deepgym.harbor import HarborEnvironment
from deepgym.harbor.collect_runner import MARK
from deepgym.sandboxes import ExecResult
from tests.cli_relay_stand_ins import HOST_KEY
from tests.harbor_cli_support import StandIn, _task, cli_service  # noqa: F401
from tests.harbor_folder_support import failing
from tests.test_harbor_collect import OFFLINE, WRONG, left
from tests.test_harbor_isolation import _index

CODEX = CodexAgent(model='fixture-model', api_key=HOST_KEY, host_relay=True)


def with_hook(root: Path, *, permit: bool = False) -> HarborEnvironment:
    """The task of these stand-ins with one hook, online if *permit*."""
    _task(root, permit=permit)
    config = root / 'task.toml'
    config.write_text(f'{config.read_text()}\n[[verifier.collect]]\ncommand = "dump"\n')
    return HarborEnvironment.from_dir(root)


@pytest.mark.parametrize(('strict', 'permit'), [(False, True), (False, False), (True, True)])
def test_a_hook_runs_once_the_cli_has_ended(
    service: StandIn, tmp_path: Path, keys: None, strict: bool, permit: bool
) -> None:
    box = service.agent
    box.answers[:0] = [answer for answer in left(WRONG).answers if MARK in answer]
    env = with_hook(tmp_path, permit=permit)
    _, grade = DeepGym(mode='e2b', strict=strict).run_episode(env, CODEX)
    assert grade.passed and '`dump` ended with exit code 3' in grade.stderr
    assert _index(box, MARK) < _index(box, "'pack'")
    online = permit and not strict  # as the CLI's own commands
    assert (OFFLINE in box.commands[_index(box, MARK)]) is not online
    if strict:
        assert _index(box, 'control.py stop') < _index(box, MARK)


def test_it_is_named_also_where_the_files_cannot_be_taken(
    service: StandIn, tmp_path: Path, keys: None
) -> None:
    box = service.agent
    box.answers[:0] = [answer for answer in left(WRONG).answers if MARK in answer]
    failing(box, "'pack'", ExecResult(1, 'the disk is full'))
    _, grade = DeepGym(mode='e2b').run_episode(with_hook(tmp_path), CODEX)
    assert grade.score == 0 and 'the disk is full' in grade.output
    assert '`dump` ended with exit code 3' in grade.stderr
    assert grade.metrics is not None and grade.metrics['failure_phase'] == 'archive'
