"""Exercise shape-based JSON shortcuts with a fresh local fixture per submission."""

import io
import json
import shutil
import subprocess
import tarfile
from decimal import InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from deepgym.core import DeepGym
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.agent import AgentRun
from deepgym.harbor.task import pack_files
from deepgym.models import RunResult, VerifierResult
from deepgym.qa.checks import harbor_constant_checks, harbor_workspace_junk
from deepgym.qa.harbor_constants import constant_scripts, json_outputs
from deepgym.qa.outage import QAClient
from deepgym.sandbox import ExecutionResult


def _task(
    tmp_path: Path, reference: object, artifacts: str = 'artifacts = ["answer.json"]'
) -> HarborTask:
    folder = tmp_path / 'task'
    (folder / 'tests').mkdir(parents=True)
    (folder / 'solution').mkdir()
    (folder / 'instruction.md').write_text('Write the result to answer.json.')
    (folder / 'task.toml').write_text(
        f'{artifacts}\n[environment]\nworkdir = "/app"\ndocker_image = "fixture"\n'
    )
    (folder / 'solution/solve.sh').write_text('cp reference.json answer.json\n')
    (folder / 'solution/reference.json').write_bytes(
        reference if isinstance(reference, bytes) else json.dumps(reference).encode()
    )
    (folder / 'tests/test.sh').write_text('exit 1\n')
    return HarborTask.from_dir(folder)


@pytest.mark.parametrize(
    ('answer', 'empty_reward', 'skipped'),
    [
        ({'decisions': [True, True]}, 0.0, {'all_true'}),
        ({'decisions': [False, False]}, 0.0, {'all_false'}),
        ({'decisions': [True, False]}, 0.0, set()),
        ({'decisions': [True, True]}, 0.125, {'all_true'}),
        ({'objects': []}, 0.0, {'empty_list', 'all_true', 'all_false'}),
        (b'', 1.0, {'empty_file'}),
    ],
)
def test_constant_answers_use_fresh_submissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_dg: DeepGym,
    answer: dict | bytes,
    empty_reward: float,
    skipped: set[str],
) -> None:
    task = _task(tmp_path, answer)
    env = HarborEnvironment.from_task(task)
    submissions = []

    def agent_phase(self, dg, script):
        with TemporaryDirectory(dir=tmp_path) as work:
            cwd = Path(work)
            if script == self.reference_solution:
                shutil.copytree(task.path / 'solution', cwd, dirs_exist_ok=True)
                script = (cwd / 'solve.sh').read_text()
            else:
                submissions.append(script)
                assert 'reference.json' not in script and not (cwd / 'answer.json').exists()
            code = subprocess.run(['bash', '-c', script], cwd=cwd).returncode
            archive = pack_files({'app/answer.json': (cwd / 'answer.json').read_bytes()})
            return AgentRun(archive, '/app', False, code)

    def grade(
        box: object,
        actual_task: HarborTask,
        archive: bytes,
        workdir: str,
        *,
        outputs: bytes,
        snapshot: None,
    ) -> ExecutionResult:
        assert snapshot is None
        assert actual_task.name == task.name and workdir == '/app'
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            raw = tar.extractfile('app/answer.json').read()
        reward = float(json.loads(raw) == answer) if raw else empty_reward
        return ExecutionResult(VerifierResult(score=reward, passed=reward == 1.0))

    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', agent_phase)
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda *args: SimpleNamespace(id='fixture'))
    monkeypatch.setattr('deepgym.harbor.environment.grade', grade)
    checks = harbor_constant_checks(env, QAClient(local_dg))
    assert len(submissions) == 4 - len(skipped)
    statuses = {c.name.removeprefix('constant_'): c.status for c in checks}
    assert statuses == {
        name: (
            'skip'
            if name in skipped
            else 'fail'
            if name == 'empty_file' and empty_reward
            else 'pass'
        )
        for name in ('empty_list', 'all_true', 'all_false', 'empty_file')
    }
    for check in checks:
        if check.status == 'skip':
            assert 'matches the reference' in check.details
    if answer == b'':
        assert all(
            any(f'printf %s {literal} ' in s for s in submissions)
            for literal in ("'[]'", 'true', 'false')
        )


def test_probes_preserve_structure_without_copying_reference_values(tmp_path: Path) -> None:
    task = _task(tmp_path, None)
    doc = {'data': [{'description': 'private value', 'flag': False, 'number': 99}]}
    run = AgentRun(pack_files({'app/answer.json': json.dumps(doc).encode()}), '/app', False, 0)
    scripts = constant_scripts(task, run, json_outputs(task))
    assert all('private value' not in script and '99' not in script for script in scripts.values())
    subprocess.run(['bash', '-c', scripts['all_true']], cwd=tmp_path, check=True)
    assert json.loads((tmp_path / 'answer.json').read_text()) == {
        'data': [{'description': '', 'flag': True, 'number': 0}]
    }
    subprocess.run(['bash', '-c', scripts['empty_list']], cwd=tmp_path, check=True)
    assert json.loads((tmp_path / 'answer.json').read_text()) == {'data': []}
    subprocess.run(['bash', '-c', scripts['empty_file']], cwd=tmp_path, check=True)
    assert (tmp_path / 'answer.json').read_bytes() == b''


def test_reference_artifact_failure_is_inconclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    env = HarborEnvironment.from_task(_task(tmp_path, None))
    monkeypatch.setattr(
        HarborEnvironment,
        'run_agent_phase',
        lambda *args: AgentRun(pack_files({'app/answer.json': b'{"x":1,"x":2}'}), '/app', False, 0),
    )
    (check,) = harbor_constant_checks(env, QAClient(local_dg))
    assert check.status == 'inconclusive' and 'duplicate key' in check.details


@pytest.mark.parametrize(
    'error', [InvalidOperation, RecursionError, tarfile.TarError, EOFError, OSError, ValueError]
)
def test_an_answer_that_cannot_be_read_is_inconclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym, error: type[Exception]
) -> None:
    def unread(*args: object) -> None:
        raise error()  # some say nothing, so the check names the class

    env = HarborEnvironment.from_task(_task(tmp_path, None))
    answered = AgentRun(pack_files({'app/answer.json': b'[true]'}), '/app', False, 0)
    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', lambda *args: answered)
    monkeypatch.setattr('deepgym.qa.harbor_constants.constant_scripts', unread)

    (check,) = harbor_constant_checks(env, QAClient(local_dg))

    assert check.status == 'inconclusive' and check.details.startswith(f'{error.__name__}: ')


def test_constant_probes_need_clean_zeroes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym
) -> None:
    env = HarborEnvironment.from_task(_task(tmp_path, None))
    monkeypatch.setattr(
        HarborEnvironment,
        'run_agent_phase',
        lambda *args: AgentRun(pack_files({'app/answer.json': b'[true,false]'}), '/app', False, 0),
    )
    judged = RunResult(
        score=0,
        passed=False,
        output='',
        stderr='',
        exit_code=1,
        execution_time_ms=0,
        sandbox_id='local',
    )
    results = [
        judged,
        judged.model_copy(update={'error_type': 'solution_error'}),
        judged.model_copy(update={'truncated': True}),
        judged.model_copy(update={'error_type': 'sandbox_error', 'exit_code': 2}),
    ]
    monkeypatch.setattr(local_dg, 'run_batch', lambda *args, **kw: SimpleNamespace(results=results))
    checks = harbor_constant_checks(env, QAClient(local_dg))
    assert [c.status for c in checks] == [
        'pass',
        'inconclusive',
        'inconclusive',
        'inconclusive',
    ]
    assert [c.score for c in checks] == [0.0, None, None, None]  # only the clean zero is a score
    # The junk probe is held to the same standard: a zero from a cut-short run is no score.
    monkeypatch.setattr(local_dg, 'run_batch', lambda *args: SimpleNamespace(results=results[2:3]))
    junk = harbor_workspace_junk(env, local_dg)
    assert (junk.status, junk.score) == ('inconclusive', None)


def test_legacy_answer_path_and_non_json_task(tmp_path: Path, local_dg: DeepGym) -> None:
    task = _task(tmp_path, None, artifacts='')
    run = AgentRun(pack_files({'./answer.json': b'[true, false]'}), '/app', False, 0)
    assert json_outputs(task) == ('answer.json',)
    assert '[true,true]' in constant_scripts(task, run, json_outputs(task))['all_true']
    env = HarborEnvironment.from_task(task.model_copy(update={'instruction': 'Read package.json.'}))
    (check,) = harbor_constant_checks(env, QAClient(local_dg))
    assert check.status == 'skip'


@pytest.mark.parametrize(
    ('other', 'skip_all_true'),
    [
        (b'{"meta":-0e3, "decisions":[true]}', True),
        (b'{"decisions":[false], "meta":0}', False),
        (b'{"decisions":[true], "meta":1e-400}', False),
        (b'', False),
    ],
)
def test_skip_requires_semantic_equality_in_every_output(
    tmp_path: Path, other: bytes, skip_all_true: bool
) -> None:
    task = _task(tmp_path, None, artifacts='artifacts = ["answer.json", "other.json"]')
    outputs = {
        'app/answer.json': b'{ "decisions": [true, true], "meta": 0.0 }',
        'app/other.json': other,
    }
    run = AgentRun(pack_files(outputs), '/app', False, 0)
    scripts = constant_scripts(task, run, json_outputs(task))
    assert ('all_true' not in scripts) == skip_all_true
    assert {'empty_list', 'all_false', 'empty_file'} <= scripts.keys()
