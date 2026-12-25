"""The script the UI's empty Traces page tells a new user to run."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.traces import read_summary

PAGE = Path(__file__).parents[1] / 'console-ui' / 'components' / 'traces' / 'trace-list.tsx'
SCRIPT = re.search(r'const RECORD_SNIPPET = `(.*?)`;', PAGE.read_text(), re.DOTALL)[1]


def test_the_traces_page_script_records_a_trace_as_pasted(tmp_path: Path) -> None:
    # With an escape or a placeholder the page would show other text than the file holds.
    assert '\\' not in SCRIPT and '${' not in SCRIPT

    # A new process with its own home and the default folder: the script writes to
    # ~/.deepgym/traces.
    env = {key: value for key, value in os.environ.items() if key != 'DEEPGYM_TRACES_DIR'}
    ran = subprocess.run(
        [sys.executable, '-c', SCRIPT],
        env={**env, 'HOME': str(tmp_path)},
        capture_output=True,
        text=True,
    )

    assert ran.returncode == 0, ran.stderr
    [path] = (tmp_path / '.deepgym' / 'traces').glob('*.jsonl')
    trace = read_summary(path)
    assert (trace.provenance.env.name, trace.steps, trace.result.passed) == (
        'invoice_total',
        3,
        True,
    )
    # Where Docker runs, a script that asks for it passes too: the page promises no sandbox.
    assert trace.provenance.provider == 'local'


@pytest.mark.parametrize(
    'answer',
    [
        None,
        '',
        '1549.75\n',
        '2529\n',
        '2529.76\n',
        '2529.75\n980.00\n',
        '1200.5\n1549.75\n2529.75\n',
    ],
    ids=[
        'no file',
        'an empty file',
        'a row left out',
        'no decimals',
        'a cent off',
        'an extra line',
        'running totals',
    ],
)
def test_the_scripts_grader_fails_a_wrong_answer(tmp_path: Path, answer: str | None) -> None:
    verifier = re.search(r"final_verifier_code='''(.*?)'''", SCRIPT, re.DOTALL)[1]
    if answer is not None:
        (tmp_path / 'total.txt').write_text(answer)

    ran = subprocess.run(
        [sys.executable, '-c', verifier], cwd=tmp_path, capture_output=True, text=True
    )

    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout) == {'score': 0.0, 'passed': False}
