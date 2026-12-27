"""Run the Harbor QA gate against a local JSON task whose key is all true."""

import io
import os
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from deepgym.core import DeepGym
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.harbor.agent import AgentRun
from deepgym.harbor.reward_file import reward_result
from deepgym.harbor.task import pack_files
from deepgym.qa import QAOptions, run_qa
from deepgym.sandbox import ExecutionResult
from deepgym.sandboxes import ExecResult
from tests.test_harbor_isolation import _box


@pytest.mark.parametrize('has_reference', [True, False])
def test_harbor_report_runs_shipped_canaries_and_native_probes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_dg: DeepGym, has_reference: bool
) -> None:
    task = tmp_path / 'task'
    wrong = """printf '%s' '{"decisions":[false,true]}' > /tmp/answer.json"""
    files = {
        'instruction.md': 'Write your decisions to /tmp/answer.json.',
        'task.toml': 'artifacts = ["/tmp/answer.json"]\n[environment]\n'
        'workdir = "/tmp"\ndocker_image = "qa-fixture"',
        'validation/canaries/wrong.sh': wrong,
        'tests/test.sh': """answer=$(cat answer.json 2>/dev/null)\n"""
        """if [ "$answer" = '{"decisions":[true,true]}' ]; """
        'then echo 1; else echo 0; fi',
    }
    if has_reference:
        files['solution/solve.sh'] = (
            """printf '%s' '{"decisions":[true,true]}' > /tmp/answer.json"""
        )
    for name, content in files.items():
        path = task / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    submitted = []

    def run_agent(env: HarborEnvironment, dg: DeepGym, script: str) -> AgentRun:
        # Give each trusted fixture script its own local equivalent of the sandbox's /tmp.
        if script == env.reference_solution:
            script = env.harbor_task.solution['solve.sh'].decode()
        submitted.append(script)
        with TemporaryDirectory(dir=tmp_path) as work:
            proc = subprocess.run(
                ['bash', '-c', script.replace('/tmp', work)], cwd=work, env={'PATH': os.defpath}
            )
            answer = Path(work) / 'answer.json'
            artifacts = {'tmp/answer.json': answer.read_bytes()} if answer.is_file() else {}
            return AgentRun(pack_files(artifacts), '/tmp', False, proc.returncode)

    def grade(
        _box: object,
        task: HarborTask,
        archive: bytes,
        workdir: str,
        *,
        outputs: bytes,
        snapshot: None,
    ) -> ExecutionResult:
        assert snapshot is None
        assert workdir == '/tmp'
        with (
            TemporaryDirectory(dir=tmp_path) as work,
            tarfile.open(fileobj=io.BytesIO(archive)) as tar,
        ):
            if 'tmp/answer.json' in tar.getnames():
                with tar.extractfile('tmp/answer.json') as stream:
                    (Path(work) / 'answer.json').write_bytes(stream.read())
            proc = subprocess.run(
                ['bash'],
                input=task.tests['test.sh'],
                cwd=work,
                env={'PATH': os.defpath},
                capture_output=True,
                check=True,
            )
        return ExecutionResult(
            reward_result('reward.txt\n' + proc.stdout.decode(), ExecResult(0, ''))
        )

    monkeypatch.setattr(HarborEnvironment, 'run_agent_phase', run_agent)
    monkeypatch.setattr(local_dg, 'open_sandbox', lambda env: _box())
    monkeypatch.setattr('deepgym.harbor.environment.grade', grade)
    report = run_qa(task, local_dg, QAOptions(reruns=1))
    checks = {check.name: check for check in report.checks}
    assert submitted.count(wrong) == 2
    assert checks['controls'].status == 'inconclusive'
    if has_reference:
        assert checks['reference_passes'].passed and checks['deterministic'].passed
        assert checks['constant_all_true'].status == 'skip'
        assert 'matches the reference' in checks['constant_all_true'].details
        assert report.status == 'inconclusive'
        assert all(
            checks[f'constant_{kind}'].passed for kind in ('empty_list', 'all_false', 'empty_file')
        )
        assert checks['workspace_junk'].passed
    else:
        assert checks['reference_passes'].status == report.status == 'inconclusive'
