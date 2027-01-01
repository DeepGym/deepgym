"""A local session grades with verifiers of any size."""

from __future__ import annotations

import contextlib
import os
import stat

import pytest

from deepgym import Action, DeepGym, MultiTurnEnvironment

# No command line can hold this: Linux allows 128 KB in one argument, macOS 1 MB in all of them.
GRADE = f"""\
import json
LONG = '{'é' * 600_000}'
right = open('answer.txt', encoding='utf-8').read() == LONG[-1]
"""
STEP = f'{GRADE}print(float(right))\n'
FINAL = f"{GRADE}print(json.dumps({{'score': float(right), 'passed': right}}))\n"
# Prints the number of each file that the program got open, but for the standard ones.
OPEN_FILES = """\
import contextlib, os, stat
for fd in range(3, 256):
    with contextlib.suppress(OSError):
        if stat.S_ISREG(os.fstat(fd).st_mode):
            print(fd)
"""


@pytest.mark.parametrize(('answer', 'score'), [('é', 1), ('e', 0)])
def test_a_local_session_grades_with_verifiers_of_any_size(answer: str, score: int) -> None:
    env = MultiTurnEnvironment(task='t', step_verifier_code=STEP, final_verifier_code=FINAL)
    with DeepGym(mode='local').session(env) as session:
        session.start()
        write = Action(action_type='write_file', path='answer.txt', content=answer)
        reward = session.step(write).reward
        result = session.score()

    assert (reward, result.score, result.has_verdict) == (score, score, True)


def test_a_local_verifiers_own_text_stays_open_for_nobody() -> None:
    """Not for a program that the verifier starts, nor in the host after the session."""
    verifier = (
        f'import json, subprocess, sys\nstarts = [sys.executable, "-c", {OPEN_FILES!r}]\n'
        'ran = subprocess.run(starts, close_fds=False, stdout=subprocess.PIPE, check=True)\n'
        "print(json.dumps({'score': 1, 'passed': True, 'details': ran.stdout.decode()}))\n"
    )
    before = _files_without_a_name()
    _, result = DeepGym(mode='local').run_episode(
        MultiTurnEnvironment(task='t', final_verifier_code=verifier),
        lambda _: Action(action_type='done'),
    )

    assert (result.score, result.output) == (1, '')
    assert _files_without_a_name() <= before


def _files_without_a_name() -> int:
    """How many this process has open."""
    count = 0
    for fd in os.listdir('/dev/fd'):
        with contextlib.suppress(OSError):
            file = os.fstat(int(fd))
            count += stat.S_ISREG(file.st_mode) and not file.st_nlink
    return count


def test_a_local_verifier_may_use_base64_without_importing_it() -> None:
    verifier = (
        "import json\nright = base64.b64decode('b2s=') == b'ok'\n"
        "print(json.dumps({'score': float(right), 'passed': right}))\n"
    )
    env = MultiTurnEnvironment(task='t', final_verifier_code=verifier)
    _, result = DeepGym(mode='local').run_episode(env, lambda _: Action(action_type='done'))

    assert (result.score, result.has_verdict) == (1, True)
