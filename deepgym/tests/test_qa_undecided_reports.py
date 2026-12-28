"""The UI's tests of an undecided gym read reports that the gate writes, not made-up ones.

``console-ui/test/undecided-reports.json`` holds them. After an intended change of the gate's
words, write it again with

    DEEPGYM_UPDATE_GOLDEN=1 pytest tests/test_qa_undecided_reports.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import httpx
import pytest

from deepgym.core import DeepGym
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QAOptions, run_qa
from tests.provider_outages import SAID, no_sandbox
from tests.test_harbor import BUILT
from tests.test_qa_no_verdict import _add_controls

REPORTS = Path(__file__).parents[1] / 'console-ui' / 'test' / 'undecided-reports.json'
UPDATE = os.environ.get('DEEPGYM_UPDATE_GOLDEN') == '1'

_OPENS = '    try:\n        function = getattr('
"""Where the verifier of ``deepgym new`` opens the answer."""

_BEFORE = {
    # Not on the empty answer: one that breaks on every run fails. And before it reads the answer.
    'verifier-raises': (
        "    import os\n\n    rates = lambda day: {'EUR': 1.0}['CHF']\n"
        '    if os.path.getsize(solution_path):\n'
        '        rates(0)\n'
    ),
    'verifier-prints': (
        "    print('.\\n' * 400, flush=True)\n    import os\n\n    os.kill(os.getpid(), 9)\n"
    ),
    # On one control, as a machine short of memory may do.
    'verifier-killed-once': (
        "    if 'Decimal' in open(solution_path).read():\n"
        '        import os\n\n'
        '        os.kill(os.getpid(), 9)\n'
    ),
}
"""What the verifier of each new gym does before that."""


def _new_gym(path: Path, before: str) -> Path:
    gym = scaffold('gym', 'function', path.parent).rename(path)
    verifier = gym / 'verifier.py'
    text = verifier.read_text(encoding='utf-8')
    assert text.count(_OPENS) == 1
    verifier.write_text(text.replace(_OPENS, before + _OPENS), encoding='utf-8')
    return gym


def _harbor_task(path: Path, controls: bool) -> Path:
    """A task whose image has to be built, with a control of each kind and a canary or none."""
    shutil.copytree(BUILT, path)
    solve = path / 'solution' / 'solve.sh'
    solve.parent.mkdir()
    solve.write_text('echo hello > hello.txt\n')
    if controls:
        _add_controls(path, solve)
        canary = path / 'validation' / 'canaries' / 'copy.sh'
        canary.parent.mkdir(parents=True)
        canary.write_text('cp instruction.md hello.txt\n')
    return path


def _steady(details: str) -> str:
    """*details* without what differs between machines, how many files an answer can read, and
    between runs and Python versions in a traceback: its paths, line numbers and the marks under
    its lines."""
    details = re.sub(r'in the [\d,]+ files where', 'in the 1,000 files where', details)
    details = re.sub(r'"[^"\n]*(/judge/verifier\.py", line) \d+', r'"/tmp\1 1', details)
    return re.sub(r'\n[ ~^]*\^[ ~^]*(?=\n)', '', details)


@pytest.mark.skipif(os.name != 'posix', reason='a signal ends one verifier')
def test_the_page_is_tested_on_reports_the_gate_writes(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    gyms = [_new_gym(tmp_path / name, before) for name, before in _BEFORE.items()]
    gyms += [
        _harbor_task(tmp_path / 'harbor', controls=False),
        _harbor_task(tmp_path / 'harbor-controls', controls=True),
    ]
    reports = {gym.name: run_qa(gym, local_dg, QAOptions(reruns=1)) for gym in gyms}
    no_sandbox(monkeypatch, httpx.ConnectError(SAID))
    gym = scaffold('gym', 'function', tmp_path).rename(tmp_path / 'provider-down')
    reports[gym.name] = run_qa(gym, DeepGym(mode='e2b'), QAOptions(reruns=1))
    assert {report.status for report in reports.values()} == {'inconclusive'}

    checks = {
        name: [
            check.model_dump(mode='json') | {'details': _steady(check.details)}
            for check in report.checks
        ]
        for name, report in reports.items()
    }
    if UPDATE:
        REPORTS.write_text(json.dumps(checks, indent=2) + '\n', encoding='utf-8')
    assert checks == json.loads(REPORTS.read_text(encoding='utf-8'))
