"""The bundled starter examples: kept in the library, never listed by the UI, even once run."""

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import registry
from deepgym.console.run_store import RunStore
from deepgym.qa.report import QAReport, write_report
from deepgym.registry import entry_label, is_example, list_environments
from tests.console_client import make_client
from tests.test_console_compare import _group
from tests.test_console_yours import _traced

# The coding puzzles and small demos the library ships for its tests, docs and quickstart.
EXAMPLE_FAMILIES = Counter(
    {
        'array-string': 7,
        'hash-map-search': 3,
        'dynamic-programming': 4,
        'graph-tree': 3,
        'practical-applied': 3,
        'filesystem-cli': 2,
        'tool-use': 2,
        'cyberbench': 1,
    }
)


@pytest.fixture()
def client(tmp_path: Path, registry_cache: Path) -> TestClient:
    """A console whose registry cache is a temp folder, so only the built-in gyms are there."""
    return make_client(tmp_path)


def _labels(entries: list[dict]) -> set[str]:
    return {entry_label(entry) for entry in entries}


def test_the_examples_are_the_puzzles_and_demos_the_library_ships(registry_cache: Path) -> None:
    every = list_environments()
    examples = [entry for entry in every if is_example(entry)]

    assert Counter(entry['family'] for entry in examples) == EXAMPLE_FAMILIES
    # The other built-in gyms are no examples.
    assert {entry['family'] for entry in every if not is_example(entry)} == {
        'computer-use',
        'cyberbench',
        'jq-repair',
        'oss_python_fixes',
    }


def test_the_list_leaves_out_every_example_even_once_run(
    client: TestClient, tmp_path: Path
) -> None:
    every = list_environments()
    # A trace or a run makes any other gym of the library yours (tests/test_console_yours.py).
    for label in _labels(every):
        _traced(tmp_path, label)
    _group(RunStore(tmp_path / 'console.db'), [(label, 1.0) for label in _labels(every)])

    listed = client.get('/api/environments').json()
    single_turn = client.get('/api/environments?kind=single-turn').json()

    assert {env['id'] for env in listed} == _labels(every) - _labels(
        [entry for entry in every if is_example(entry)]
    )
    assert {env['family'] for env in single_turn} == {'cyberbench', 'jq-repair', 'oss_python_fixes'}


def test_an_example_still_opens_by_its_id(client: TestClient) -> None:
    detail = client.get('/api/environments/reverse_string')

    assert detail.status_code == 200
    assert detail.json()['name'] == 'Reverse String'
    assert registry.load_environment('reverse_string').reference_solution


def test_a_gym_of_your_own_is_listed_in_an_example_family(
    client: TestClient, tmp_path: Path
) -> None:
    env_dir = tmp_path / 'mine' / 'reverse_words'
    env_dir.mkdir(parents=True)
    registry.register_benchmark('mine', [env_dir], {'family': 'array-string'})

    listed = {env['id'] for env in client.get('/api/environments').json()}

    # Only the registry's own flag hides a gym, never its family.
    assert 'mine/reverse_words' in listed


def test_the_qa_list_leaves_out_an_examples_reports(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    # A gym of your own in a folder named as an example is no example.
    mine = tmp_path / 'gyms' / 'reverse_string'
    mine.mkdir(parents=True)
    registry.register_benchmark('local', [mine], {})
    # An example is matched by the folder a name loads: its id, its folder name
    # (web_path_traversal_toy is cyber/web_path_traversal_toy's) or its path under the
    # library's envs/ (data_pipeline's is nested).
    examples = ('fizzbuzz', 'web_path_traversal_toy', 'tool_use/data_pipeline')
    for environment in (*examples, 'todo_list', 'my_gym', 'local/reverse_string'):
        write_report(QAReport.from_run(environment, []))
    # Each one run, with its trace: a run makes a gym yours, an example never.
    _group(
        RunStore(tmp_path / 'console.db'),
        [(name, 1.0) for name in (*examples, 'todo_list', 'my_gym')],
    )
    for name in (*examples, 'todo_list', 'my_gym'):
        _traced(tmp_path, name)

    listed = [report['environment'] for report in client.get('/api/qa').json()]
    environments = {env['id'] for env in client.get('/api/environments').json()}

    assert sorted(listed) == ['local/reverse_string', 'my_gym', 'todo_list']
    assert client.get('/api/qa?environment=tool_use/data_pipeline').json() == []
    assert 'local/reverse_string' in environments


def test_a_folders_qa_report_is_left_out_for_an_examples_folder_or_a_copy_of_one(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`deepgym qa FOLDER` names the report after the folder and keeps the folder's path."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    mine = tmp_path / 'work' / 'reverse_string'  # not registered: QA'd as a folder only
    mine.mkdir(parents=True)
    # A copy keeps the example's metadata.json, under a name and with a task of its own.
    copy = tmp_path / 'work' / 'pipeline_base'
    shutil.copytree(registry.environment_dir('tool_use/data_pipeline'), copy)
    (copy / 'task.md').write_text('Filter the rows.\n')
    # A gym started from it with an id of its own is yours, as is a copy of a gym no example.
    own = tmp_path / 'work' / 'pipeline_mine'
    shutil.copytree(copy, own)
    (own / 'metadata.json').write_text(json.dumps({'id': 'pipeline-mine'}))
    other = tmp_path / 'work' / 'log_triage'
    shutil.copytree(registry.environment_dir('cyber/cve_2021_44228_log_triage'), other)
    for folder in (mine, registry.environment_dir('reverse_string'), copy, own, other):
        report = QAReport.from_run(folder.name, [])
        write_report(report.model_copy(update={'folder': str(folder.resolve())}))

    listed = {report['folder'] for report in client.get('/api/qa').json()}

    assert listed == {str(folder.resolve()) for folder in (mine, own, other)}


def test_an_examples_own_folder_registered_again_is_still_the_example(
    registry_cache: Path,
) -> None:
    # The folder is loaded twice then: by the library's entry, which is read first, and the link.
    registry.register_benchmark('local', [registry.environment_dir('reverse_string')], {})

    assert registry.examples_among(['local/reverse_string']) == {'local/reverse_string'}


def test_the_run_lists_leave_out_an_examples_runs(client: TestClient, tmp_path: Path) -> None:
    store = RunStore(tmp_path / 'console.db')
    # Examples as records name them: by id, folder name or path under the library's envs/.
    names = [
        'fizzbuzz',
        'web_path_traversal_toy',
        'cyber/web_path_traversal_toy',
        'tool_use/data_pipeline',
    ]
    examples = _group(store, [(name, 1.0) for name in names])
    mixed = _group(store, [('reverse_string', 1.0), ('mine/reverse_string', 1.0)])
    example_run = store.page({'group_id': examples}, 0, None).runs[0]  # this store lists all

    runs = client.get('/api/runs').json()
    stats = client.get('/api/runs/stats').json()
    groups = client.get('/api/runs/groups').json()
    compared = client.get(f'/api/runs/compare?a={examples}&b={mixed}')

    assert [run['environment'] for run in runs['runs']] == ['mine/reverse_string']
    assert runs['total'] == 1
    assert stats['current']['runs'] == 1
    assert [row['environment'] for row in stats['environments']] == ['mine/reverse_string']
    assert groups['total'] == 1
    assert [
        (row['group_id'], row['run_count'], row['environments']) for row in groups['groups']
    ] == [(mixed, 1, ['mine/reverse_string'])]
    assert compared.status_code == 404  # every run of it is an example's: no group to compare
    assert client.get(f'/api/runs/{example_run.id}').status_code == 200  # its link still opens
