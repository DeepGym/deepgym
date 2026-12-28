"""Population checks for screening without a model or sandbox."""

import json
from pathlib import Path

import pytest

from deepgym import registry
from deepgym.harbor import HarborEnvironment
from deepgym.screen_tasks import resolve_screen_tasks
from deepgym.traces.schema import environment_sha256


def _task(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / 'task.md').write_text('Submit one integer.', encoding='utf-8')
    (folder / 'verifier.py').write_text('return 1.0', encoding='utf-8')
    return folder


def test_registered_suite_and_dataset_preserve_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, '_get_cache_dir', lambda: tmp_path)
    for slug in ('first', 'second'):
        _task(tmp_path / 'sample' / slug)
    entries = [{'path': f'sample/{s}', 'family': 'example-suite'} for s in ('first', 'second')]
    (tmp_path / 'sample' / 'registry.json').write_text(json.dumps(entries), encoding='utf-8')
    expected = ['sample/first', 'sample/second']
    assert list(resolve_screen_tasks(['sample'])) == expected
    assert list(resolve_screen_tasks(suite='example-suite')) == expected
    assert list(resolve_screen_tasks(expected)) == expected
    with pytest.raises(ValueError, match='Duplicate'):
        resolve_screen_tasks(['first', 'sample/first'])
    entries.append({'path': 'sample/missing', 'family': 'example-suite'})
    (tmp_path / 'sample' / 'registry.json').write_text(json.dumps(entries), encoding='utf-8')
    with pytest.raises(ValueError, match='sample/missing'):
        resolve_screen_tasks(suite='example-suite')


def test_folders_use_full_loader_and_stop_at_task_boundary(tmp_path: Path) -> None:
    runner = _task(tmp_path / 'a')
    _task(runner / 'tests' / 'fixture')
    second = _task(tmp_path / 'nested' / 'a')
    (runner / 'metadata.json').write_text('{"support_files":["private.txt"]}', encoding='utf-8')
    (runner / 'private.txt').write_text('private grader data', encoding='utf-8')
    tasks = resolve_screen_tasks([str(tmp_path)])
    assert list(tasks) == [str(runner), str(second)]
    env = tasks[str(runner)]
    assert env.task == 'Submit one integer.' and env.support_files['private.txt']
    before = environment_sha256(env)
    (runner / 'private.txt').write_text('updated grader', encoding='utf-8')
    assert environment_sha256(resolve_screen_tasks([str(runner)])[str(runner)]) != before
    with pytest.raises(ValueError, match='Duplicate'):
        resolve_screen_tasks([str(tmp_path), str(second)])


def test_harbor_import_and_fingerprint_cover_grader(tmp_path: Path) -> None:
    folder = tmp_path / 'instance'
    tests = folder / 'tests'
    tests.mkdir(parents=True)
    (folder / 'task.toml').write_text('[environment]\ndocker_image = "python:3.12"\n')
    (folder / 'instruction.md').write_text('Write output.')
    grader = tests / 'test.sh'
    grader.write_text('echo 1 > /logs/verifier/reward.txt')
    tasks = resolve_screen_tasks(harbor=str(tmp_path))
    assert list(tasks) == [str(folder)]
    env = tasks[str(folder)]
    assert isinstance(env, HarborEnvironment)
    before = environment_sha256(env)
    grader.write_text('echo 0 > /logs/verifier/reward.txt')
    assert environment_sha256(resolve_screen_tasks([str(folder)])[str(folder)]) != before


def test_invalid_folder_and_empty_population_fail(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='is no gym: .* It is empty'):
        resolve_screen_tasks([str(tmp_path)])
    (tmp_path / 'metadata.json').write_text('{}')
    with pytest.raises(ValueError, match='No screen tasks'):
        resolve_screen_tasks([str(tmp_path)])
    (tmp_path / 'task.md').write_text('Missing grader.')
    with pytest.raises(ValueError, match='verifier.py'):
        resolve_screen_tasks([str(tmp_path)])
    with pytest.raises(ValueError, match='at least one'):
        resolve_screen_tasks()


def test_session_step_limit_is_removed_before_fingerprinting(tmp_path: Path) -> None:
    folder = _task(tmp_path / 'episode')
    (folder / 'metadata.json').write_text('{"type":"multi-turn","max_steps":1}')
    configured = registry.load_environment_dir(folder)
    screen = resolve_screen_tasks([str(folder)])[str(folder)]
    assert configured.max_steps == 1 and screen.max_steps is None
    assert environment_sha256(configured) != environment_sha256(screen)
