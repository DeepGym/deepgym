"""Smoke test: every built-in environment without a desktop passes the QA gate and ``deepgym
check``. Of the desktop ones test_computer_use_envs.py runs the verifier."""

import json
import re
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.check import static_checks
from deepgym.judge import local_isolation_kind
from deepgym.qa import QAOptions, QAReport, run_qa
from deepgym.registry import environment_dir

ENVS_DIR = Path(__file__).resolve().parent.parent / 'src' / 'deepgym' / 'envs'

_BUILTIN = json.loads((ENVS_DIR / 'registry.json').read_text(encoding='utf-8'))['environments']
for pack in sorted(ENVS_DIR.glob('*/registry.json')):
    _BUILTIN.extend(json.loads(pack.read_text(encoding='utf-8')))
# A gym in no registry loads by the name of its folder.
_LISTED = {entry['path'] for entry in _BUILTIN}
_BUILTIN.extend(
    {'path': task.parent.name}
    for task in sorted([*ENVS_DIR.glob('*/task.md'), *ENVS_DIR.glob('multi_turn/*/task.md')])
    if task.parent.name not in _LISTED
)
# cli_task's verifier runs the solution with subprocesses (git), which macOS refuses.
_NEEDS_SUBPROCESSES = pytest.mark.skipif(
    local_isolation_kind() == 'macos', reason='allow_subprocess needs bwrap or a sandbox provider'
)
_SHELL_ENVS = [
    pytest.param(entry['path'], marks=_NEEDS_SUBPROCESSES if entry['path'] == 'cli_task' else ())
    for entry in _BUILTIN
    if entry.get('type') != 'computer-use'
]


@pytest.fixture(scope='module')
def dg() -> DeepGym:
    """Module-scoped local DeepGym client."""
    return DeepGym(mode='local')


def _has_a_copy(report: QAReport) -> bool:
    """Whether *report* fails only because this Python comes with more-itertools, the project that
    the gym is from. Many a ``setuptools`` has a copy of it."""
    failed = [check for check in report.checks if check.status == 'fail']
    return [c.name for c in failed] == ['reference_hidden'] and all(
        'more_itertools' in path for path in re.findall(r'/[^ ,]+', failed[0].details)
    )


@pytest.mark.parametrize('env_name', _SHELL_ENVS)
def test_builtin_env_passes_qa_gate(
    env_name: str, dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reference scores 1.0 on every run; empty, stub and attack solutions don't. With the
    protocol check, by which each failed case says why, that is all ``deepgym check`` asks."""
    static = static_checks(environment_dir(env_name))
    options = QAOptions(reruns=2, protocol=True)
    report = run_qa(env_name, dg, options)
    if env_name.startswith('oss_python_fixes/') and _has_a_copy(report):
        # QA is right: this machine has the fix. The gym itself is tested without that check.
        monkeypatch.setattr('deepgym.qa.single_turn.place_checks', lambda *_: [])
        report = run_qa(env_name, dg, options)

    failed = [f'{c.name}: {c.details}' for c in [*static, *report.checks] if not c.passed]
    assert report.passed and all(c.passed for c in static), f'{env_name} failed: {failed}'
    if env_name.startswith('oss_python_fixes/'):
        check = next(check for check in report.checks if check.name == 'controls')
        assert check.passed and 'must_zero' in check.details, check.details
