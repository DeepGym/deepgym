"""The manifest.json of a set export: when it is written, and the QA state it records."""

import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.factory.approval import APPROVAL_FILE, approve, content_hashes
from deepgym.harbor import export_set as export_set_module
from deepgym.harbor.export_set import MANIFEST_FILE, export_set
from deepgym.qa.report import QACheck, QAReport
from deepgym.registry import load_environment_dir
from deepgym.traces.schema import environment_sha256
from tests.conftest import ENVS_DIR
from tests.test_harbor_export_set import _listed, _register

pytestmark = pytest.mark.usefixtures('registry_cache')

_CHECKS = ('reference_passes', 'deterministic', 'empty_fails')
"""The checks of the passing QA report :func:`_approved` records."""

_LISTED = dict.fromkeys(_CHECKS, 'pass') | {'mutants_killed': 'skip'}
"""What the manifest lists of that report, which nobody asked for the mutation check."""


def _approved(gym: Path) -> Path:
    """*gym*, approved by a QA report that passed :data:`_CHECKS`."""
    checks = [QACheck(name=name, status='pass', details='') for name in _CHECKS]
    approve(gym, QAReport.from_run(gym.name, checks), 'Jane', content_hashes(gym), [])
    return gym


_KILLED_IN_THE_MANIFEST_WRITE = """
import io, os, signal, sys
from pathlib import Path
from deepgym.harbor.export_set import export_set

class Dying:
    def __init__(self, file):
        self.file = file
    def __getattr__(self, name):
        return getattr(self.file, name)
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.file.close()
    def write(self, text):
        if text.startswith('{\\n  "tasks"'):
            self.file.write(text[: len(text) // 2])
            self.file.flush()
            os.kill(os.getpid(), signal.SIGKILL)
        return self.file.write(text)

real_open = io.open
io.open = lambda file, mode='r', *a, **k: (
    Dying(real_open(file, mode, *a, **k)) if 'w' in mode and 'b' not in mode
    else real_open(file, mode, *a, **k)
)
export_set([Path(sys.argv[1])], Path(sys.argv[2]))
"""
"""Export one gym folder and die, as from SIGKILL, halfway through writing its manifest."""


def test_the_manifest_lists_each_task_as_soon_as_it_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = export_set_module.export_environment

    def stop_at_two_sum(env: object, out_dir: Path) -> Path:
        if getattr(env, 'name', None) == 'two_sum':
            raise KeyboardInterrupt
        return real(env, out_dir)

    monkeypatch.setattr(export_set_module, 'export_environment', stop_at_two_sum)
    with pytest.raises(KeyboardInterrupt):
        export_set(['coin_change', 'two_sum'], tmp_path / 'pack')

    assert [task['folder'] for task in _listed(tmp_path / 'pack')] == ['coin_change']


def test_an_export_killed_while_writing_the_manifest_leaves_the_next_one_working(
    tmp_path: Path,
) -> None:
    out = tmp_path / 'pack'
    export_set([ENVS_DIR / 'two_sum'], out)
    command = [sys.executable, '-c', _KILLED_IN_THE_MANIFEST_WRITE, ENVS_DIR / 'coin_change', out]

    killed = subprocess.run(command, capture_output=True, check=False)

    assert killed.returncode == -signal.SIGKILL, killed.stderr
    exported, failed = export_set([ENVS_DIR / 'fizzbuzz'], out)
    assert [task.folder for task in exported] == ['fizzbuzz'] and not failed
    assert [task['folder'] for task in _listed(out)] == ['fizzbuzz', 'two_sum']
    assert (out / 'coin_change').is_dir()  # written, though the kill kept it off the list


@pytest.mark.parametrize(
    'foreign', ['{"tasks": "not ours"}', '{"name": "my dataset", "tasks": []}', 'not json']
)
def test_a_second_export_adds_to_the_manifest_and_a_foreign_one_stops_it(
    tmp_path: Path, foreign: str
) -> None:
    out = tmp_path / 'pack'
    export_set(['two_sum'], out)

    exported, failed = export_set(['coin_change', 'two_sum'], out)

    assert [task.folder for task in exported] == ['coin_change']
    assert 'already exists' in str(failed['two_sum'])
    assert [task['folder'] for task in _listed(out)] == ['coin_change', 'two_sum']
    (out / MANIFEST_FILE).write_text(foreign, encoding='utf-8')
    with pytest.raises(ValueError, match='was not written by deepgym harbor export'):
        export_set(['fizzbuzz'], out)
    assert not (out / 'fizzbuzz').exists()
    assert (out / MANIFEST_FILE).read_text(encoding='utf-8') == foreign


def test_a_gym_exported_again_after_a_change_gets_its_new_fingerprint(tmp_path: Path) -> None:
    gym, out = shutil.copytree(ENVS_DIR / 'coin_change', tmp_path / 'ledger'), tmp_path / 'out'
    export_set([gym], out)
    (gym / 'task.md').write_text('Another task.\n', encoding='utf-8')
    shutil.rmtree(out / 'ledger')  # as the error on exporting it again asks

    exported, failed = export_set([gym], out)

    assert not failed
    fingerprint = environment_sha256(load_environment_dir(gym))
    assert [task['environment_sha256'] for task in _listed(out)] == [fingerprint]
    assert exported[0].environment_sha256 == fingerprint


def test_the_manifest_holds_the_qa_checks_of_an_approval_that_still_matches(
    tmp_path: Path,
) -> None:
    gym = _approved(shutil.copytree(ENVS_DIR / 'coin_change', tmp_path / 'ledger'))
    changed = shutil.copytree(gym, tmp_path / 'changed')
    (changed / 'task.md').write_text('Another task.\n', encoding='utf-8')

    exported, failed = export_set([gym, changed], tmp_path / 'out')

    assert not failed
    assert [(task.environment, task.qa.model_dump()) for task in exported] == [
        ('ledger', {'approval': 'pass', 'checks': _LISTED}),
        ('changed', {'approval': 'fail', 'checks': {}}),
    ]


def test_a_registered_gym_keeps_the_qa_checks_of_its_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = _approved(shutil.copytree(ENVS_DIR / 'coin_change', tmp_path / 'ledger'))
    _register(monkeypatch, 'Team', gym)

    exported, failed = export_set(['team'], tmp_path / 'out')

    assert not failed
    assert [(task.environment, task.qa.model_dump()) for task in exported] == [
        ('Team/ledger', {'approval': 'pass', 'checks': _LISTED})
    ]


def test_a_gym_that_cannot_be_read_is_named_and_the_next_one_still_exports(
    tmp_path: Path,
) -> None:
    bad = shutil.copytree(ENVS_DIR / 'coin_change', tmp_path / 'bad')
    good = shutil.copytree(ENVS_DIR / 'fizzbuzz', tmp_path / 'good')
    (bad / APPROVAL_FILE).write_text('{}', encoding='utf-8')
    (bad / APPROVAL_FILE).chmod(0o000)
    try:
        exported, failed = export_set([bad, good], tmp_path / 'out')
    finally:
        (bad / APPROVAL_FILE).chmod(0o644)

    assert list(failed) == [str(bad)] and 'Permission denied' in str(failed[str(bad)])
    assert [task.folder for task in exported] == ['good']
    assert [task['folder'] for task in _listed(tmp_path / 'out')] == ['good']
