"""An answer that runs as a script can open its input and output by path, as with plain Python."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.judge import RUNTIME_SOURCE
from deepgym.models import Environment

_VERIFIER = """
from deepgym_solution import run_solution


def verify(path, test_cases_path=None):
    ran = run_solution(path, input='1 2')
    return {'score': 1.0, 'details': repr((ran.stdout, ran.stderr))}
"""
_ANSWER = """
import sys

numbers = open('/dev/stdin').read().split()
with open('/dev/stdout', 'w') as out:
    print(sum(map(int, numbers)), file=out)
with open('/dev/stderr', 'w') as note:
    note.write('done')
print('printed')
print('noted', file=sys.stderr)
"""


def test_an_answer_opens_them_in_local_mode() -> None:
    result = DeepGym(mode='local').run(Environment(task='Add.', verifier_code=_VERIFIER), _ANSWER)
    assert result.output.endswith(repr(('3\nprinted\n', 'donenoted\n'))), result


# As on gVisor, which has a mode for a file alone.
_NO_MODE_FOR_A_PIPE = """
import os, stat

def fchmod(fd, mode, real=os.fchmod):
    if stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise PermissionError
    real(fd, mode)

os.fchmod = fchmod
"""


@pytest.mark.skipif(sys.platform != 'linux', reason='only there has a pipe a mode')
@pytest.mark.parametrize(
    ('kernel', 'may'),
    [('', '0o6 0o6 0o6'), (_NO_MODE_FOR_A_PIPE, '0o0 0o6 0o6')],
    ids=['as on Linux', 'as on gVisor'],
)
def test_so_does_one_that_runs_as_a_user_of_its_own(tmp_path: Path, kernel: str, may: str) -> None:
    """As in a container or in the cloud. Here it stays our user, so it shows what others may."""
    (tmp_path / 'deepgym_solution.py').write_text(RUNTIME_SOURCE)
    (tmp_path / 'solution.py').write_text(
        'import os\n\nprint(*[oct(os.fstat(fd).st_mode & 0o7) for fd in range(3)])\n'
    )
    # It starts nothing but answers: the judge also ends every process of that user.
    (launcher := tmp_path / 'launcher').write_text('#!/bin/sh\n[ "$1" = env ] && exec "$@"\n')
    launcher.chmod(0o755)
    isolation = {'kind': 'user', 'prefix': [str(launcher)]}
    judge = 'from deepgym_solution import run_solution as run\nprint(run("solution.py", input="1"))'

    ran = subprocess.run(
        [sys.executable, '-c', kernel + judge],
        cwd=tmp_path,
        env={**os.environ, 'DEEPGYM_ISOLATION': json.dumps(isolation)},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert f"stdout='{may}\\n'" in ran.stdout, ran
