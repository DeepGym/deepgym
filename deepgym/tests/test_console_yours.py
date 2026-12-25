"""The UI lists your gyms only: one you registered from the start; one that ships with the
library, or a benchmark an import script copied into the DeepGym folder, once you ran it. The
QA list keeps the report a build of yours saved too."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from deepgym import registry
from deepgym.harbor.loader import register_tasks
from deepgym.qa.report import QACheck, QAReport, QAStatus, write_report
from deepgym.traces import write_trace
from tests.build_records import AGENT_CRASH, a_build
from tests.console_client import make_client
from tests.test_console import _judged
from tests.test_dataset import _trace, _unjudged

# Each place in the UI that lists gyms, and the request it lists them from.
PLACES = {
    'environments page': '/api/environments',
    'command palette': '/api/environments',
    'run picker': '/api/environments',
    'task set dialog': '/api/environments',
    'qa page': '/api/environments',
    'overview, before a run': '/api/environments',
    'job dialog': '/api/environments?kind=computer-use',
    'overview qa gate': '/api/qa',
    'qa page reports': '/api/qa',
}


@pytest.fixture()
def client(tmp_path: Path, registry_cache: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A console whose registry holds the library's gyms alone, with the QA folder `deepgym qa`
    writes to."""
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'qa'))
    return make_client(tmp_path)


def _traced(tmp_path: Path, environment: str) -> None:
    """Record an agent's trace of *environment*, as a run of it on the command line does."""
    trace_id = environment.replace('/', '-')
    write_trace(_trace(trace_id, env_name=environment), tmp_path / 'traces' / f'{trace_id}.jsonl')


def _listed(client: TestClient, path: str) -> set[str]:
    """The gyms *path* lists: environment ids, or the environments QA reports name."""
    return {row.get('id') or row['environment'] for row in client.get(path).json()}


@pytest.mark.parametrize('path', PLACES.values(), ids=PLACES.keys())
def test_a_place_lists_no_library_gym_until_you_run_it(
    client: TestClient, tmp_path: Path, path: str
) -> None:
    # Every gym the library ships, QA-checked: a check alone makes none of them yours.
    for entry in registry.list_environments():
        write_report(QAReport.from_run(registry.entry_label(entry), []))

    before = _listed(client, path)
    _traced(tmp_path, 'todo_list')

    assert before == set()
    assert _listed(client, path) == {'todo_list'}


def test_a_run_from_deepgym_makes_a_library_gym_yours_too(
    client: TestClient, tmp_path: Path
) -> None:
    _judged(tmp_path / 'console.db', 'cyber/cve_2021_44228_log_triage', 1)
    # A trace names a nested gym by the name it loads with.
    _traced(tmp_path, registry.load_environment('oss_python_fixes/split_after').name)

    assert _listed(client, '/api/environments') == {
        'cyber/cve_2021_44228_log_triage',
        'oss_python_fixes/split_after',
    }


def test_a_run_the_ui_leaves_out_makes_no_gym_yours(client: TestClient, tmp_path: Path) -> None:
    # No verdict: the pipeline failed, not the agent, and the UI never shows such a run.
    write_trace(
        _unjudged('todo-list', env_name='todo_list'), tmp_path / 'traces' / 'todo-list.jsonl'
    )
    write_report(QAReport.from_run('todo_list', []))

    assert _listed(client, '/api/environments') == set()
    assert _listed(client, '/api/qa') == set()


def test_a_gym_you_registered_is_listed_before_a_run_and_a_copied_benchmark_after_one(
    client: TestClient, tmp_path: Path, registry_cache: Path
) -> None:
    mine = tmp_path / 'gyms' / 'word_count'
    mine.mkdir(parents=True)
    registry.register_benchmark('local', [mine], {})
    # An import script copies a benchmark's task folders into the DeepGym folder.
    (registry_cache / 'bench' / 'task_1').mkdir(parents=True)
    entries = [{'id': 'task_1', 'path': 'environments/bench/task_1', 'type': 'computer-use'}]
    (registry_cache / 'bench' / 'registry.json').write_text(json.dumps(entries))

    before = _listed(client, '/api/environments')
    _traced(tmp_path, 'task_1')

    assert before == {'local/word_count'}
    assert _listed(client, '/api/environments') == {'local/word_count', 'bench/task_1'}


def test_the_gyms_you_ran_that_are_not_registered_leave_the_examples_out(
    client: TestClient, tmp_path: Path
) -> None:
    # Two starter examples screened, a library gym and a gym run from a folder, traced; a gym
    # of a folder run from DeepGym too.
    for name in ('coin_change', 'fizzbuzz', 'todo_list', 'notes_gym'):
        _traced(tmp_path, name)
    _judged(tmp_path / 'console.db', 'ledger_gym', 1)
    traced = client.get('/api/trace-files').json()['traces']

    # The examples' traces reach the pages, but neither list of gyms takes them.
    assert {trace['environment'] for trace in traced} == {
        'coin_change',
        'fizzbuzz',
        'todo_list',
        'notes_gym',
    }
    assert client.get('/api/unregistered').json() == ['ledger_gym', 'notes_gym']
    assert _listed(client, '/api/environments') == {'todo_list'}


def test_a_harbor_task_is_yours_whatever_its_folder_is_named(
    client: TestClient, tmp_path: Path
) -> None:
    # `deepgym harbor import --register` links each task folder by the name it has.
    tasks = [tmp_path / 'tasks' / name for name in ('task one', 'fix+build')]
    for task in tasks:
        task.mkdir(parents=True)
    register_tasks('imported', tasks)
    write_report(QAReport.from_run('imported/task one', []))

    assert _listed(client, '/api/environments') == {'imported/task one', 'imported/fix+build'}
    assert _listed(client, '/api/qa') == {'imported/task one'}


def test_a_path_out_of_its_benchmarks_folder_is_no_registered_gym(
    registry_cache: Path, tmp_path: Path
) -> None:
    gym = tmp_path / 'fix the build'
    gym.mkdir()
    registry.register_benchmark('imported', [gym], {})
    (registry_cache / 'beside').symlink_to(gym, target_is_directory=True)

    assert registry.is_linked({'path': 'imported/fix the build'})
    # It reaches a link, but not one a registration made in a benchmark's folder.
    assert not registry.is_linked({'path': 'imported/../beside'})


def test_the_qa_list_keeps_the_reports_of_your_gyms(client: TestClient, tmp_path: Path) -> None:
    registered = tmp_path / 'gyms' / 'word_count'
    registered.mkdir(parents=True)
    registry.register_benchmark('local', [registered], {})
    folder = tmp_path / 'gyms' / 'notes'  # never registered: checked as a folder only
    folder.mkdir()
    write_report(QAReport.from_run('notes', []).model_copy(update={'folder': str(folder)}))
    for environment in ('local/word_count', 'todo_list', 'ran_from_a_folder', 'never_ran'):
        write_report(QAReport.from_run(environment, []))
    _traced(tmp_path, 'ran_from_a_folder')

    # A library gym never run, and a gym nothing but an old report names, are left out.
    assert _listed(client, '/api/qa') == {'local/word_count', 'notes', 'ran_from_a_folder'}


@pytest.mark.parametrize('name', ['todo_list', 'reverse_string'], ids=['library gym', 'example'])
def test_a_gym_no_list_has_still_gives_its_report_when_asked_for_by_name(
    client: TestClient, name: str
) -> None:
    write_report(QAReport.from_run(name, []))

    assert _listed(client, '/api/qa') == set()
    assert _listed(client, f'/api/qa?environment={name}') == {name}
    assert _listed(client, '/api/qa?environment=never_checked') == set()


@pytest.mark.parametrize('name', ['todo_list', 'data_pipeline'], ids=['library gym', 'example'])
@pytest.mark.parametrize('registered', [False, True], ids=['a folder', 'registered'])
@pytest.mark.parametrize(('yours', 'theirs'), [('fail', 'pass'), ('pass', 'fail')])
@pytest.mark.parametrize('hours', [1, -1], ids=['checked later', 'checked before'])
def test_by_name_your_gym_gives_its_own_report_though_the_library_has_a_gym_of_that_name(
    client: TestClient,
    tmp_path: Path,
    name: str,
    registered: bool,
    yours: QAStatus,
    theirs: QAStatus,
    hours: int,
) -> None:
    folder = tmp_path / 'gyms' / name
    folder.mkdir(parents=True)
    if registered:
        registry.register_benchmark('local', [folder], {})
    mine, other = (
        QAReport.from_run(name, [QACheck(name='reference_passes', status=status, details='')])
        for status in (yours, theirs)
    )
    write_report(mine.model_copy(update={'folder': str(folder)}))
    # `deepgym qa --all` checks every library gym, so also the one of that name.
    checked = mine.created_at + timedelta(hours=hours)
    write_report(other.model_copy(update={'created_at': checked}))

    (row,) = client.get('/api/qa').json()

    assert row['status'] == yours
    assert client.get(f'/api/qa?environment={name}').json() == [row]


def test_the_qa_list_keeps_the_report_a_build_of_yours_saved(
    client: TestClient, tmp_path: Path
) -> None:
    # `deepgym build` saves its gate's report by the gym it tested, as `deepgym qa FOLDER` does.
    gym = tmp_path / 'deepgym-build-1-gym' / 'envs' / 'invoice_match'
    gym.mkdir(parents=True)
    fresh = QAReport.from_run('invoice_match', [])
    a_build(fresh, gym='invoice_match', gym_path=str(gym))
    write_report(fresh.model_copy(update={'folder': str(gym)}))
    # It used to save it by the gym's folder name alone, and the build's record keeps that
    # report. The second gym is named as a library one.
    for name in ('ledger', 'todo_list'):
        old = QAReport.from_run(name, [])
        a_build(old, gym=name)
        write_report(old)
    # A build whose agent crashed ran no gate, so its record holds no report.
    a_build(AGENT_CRASH)
    built = _listed(client, '/api/qa')
    # `deepgym qa todo_list` checks the library gym: its report takes the file's place.
    write_report(QAReport.from_run('todo_list', []))

    assert built == {'invoice_match', 'ledger', 'todo_list'}
    assert _listed(client, '/api/qa') == {'invoice_match', 'ledger'}
