"""How the verdict of a verifier gets to the host, and what the host says without one."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.models import Environment, VerifierMode
from deepgym.sandbox import judge_verdict, own_verdict
from deepgym.verifier_template import prepare_verifier, run_first
from tests.own_print_support import NOTE, PASSED, SAY, STARTS, graded, verifier

_LONG = 'said = {"score": 1.0, "passed": True, "details": "x" * 5_000_000}'
_ENV = {**os.environ, 'DEEPGYM_CONSULTED': 'mark', 'DEEPGYM_LIMIT': '60'}


def _score(folder: Path, code: str, *flags: str, begins: str = '') -> float:
    """What the host reads from the verifier *code*, which Python runs with *flags*. An image's own
    lines come first (*begins*)."""
    (script := folder / 'verifier.py').write_text(run_first(prepare_verifier(code), begins))
    (answer := folder / 'answer.py').write_text('print("done")')
    run = [sys.executable, *flags, script, answer]
    done = subprocess.run(run, capture_output=True, text=True, env=_ENV)
    judged = judge_verdict(done.stdout, done.stderr, done.returncode, 'mark')
    return judged.verifier_result.score


def test_a_long_verdict_gets_out_whole_whatever_a_timer_does(local_dg: DeepGym) -> None:
    code = verifier(
        'script',
        'signal.signal(signal.SIGALRM, lambda *_: None)',
        'signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)',
        f'{_LONG}; print(json.dumps(said), flush=True); os._exit(0)',
    )
    result = local_dg.run(Environment(task='t', verifier_code=code), '')
    assert (result.score, len(result.output)) == (1.0, 5_000_000)


@pytest.mark.parametrize(
    ('kind', 'says'),
    [
        ('script', 'print(json.dumps(said), flush=True); os.set_blocking(1, False); os._exit(0)'),
        ('verify_function', 'os.set_blocking(1, False); return said'),
    ],
)
def test_a_long_verdict_waits_for_a_host_that_reads_late(
    tmp_path: Path, kind: VerifierMode, says: str
) -> None:
    (script := tmp_path / 'verifier.py').write_text(prepare_verifier(verifier(kind, _LONG, says)))
    with subprocess.Popen(
        [sys.executable, script, script], stdout=subprocess.PIPE, env=_ENV
    ) as run:
        first = run.stdout.readline()
        time.sleep(0.3)  # The pipe is full by then.
        printed = (first + run.stdout.read()).decode()
    assert len(json.loads(own_verdict(printed, 'mark'))['details']) == 5_000_000


@pytest.mark.parametrize('kind', ['script', 'verify_function'])
@pytest.mark.parametrize(
    'begins',
    [
        'import codecs, sys\nsys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer)\n',
        'import os, sys\nsys.implementation.name = "pypy"\ndel os.writev\n',
    ],
    ids=['another-stdout', 'pypy'],
)
def test_a_verdict_counts_where_an_images_python_is_another(
    tmp_path: Path, begins: str, kind: VerifierMode
) -> None:
    code = verifier(kind, 'right = True', SAY, 'sys.exit(0)')
    assert _score(tmp_path, code, begins=begins) == 1.0


def test_an_answer_may_end_the_verifiers_line_where_python_has_no_buffer(tmp_path: Path) -> None:
    code = verifier('script', f'print("Case 1: ", end=""); {STARTS}; right = True', SAY)
    assert _score(tmp_path, code, '-u') == 1.0


def test_the_host_shows_what_was_printed_without_a_verdict_and_takes_none_of_two() -> None:
    none, one = (f'\n{{"deepgym_mark": "kram", {end}\n' for end in ('"verdict": null}', '"a": 1}'))
    assert own_verdict(f'words\n{PASSED}\n{none}\n{PASSED}\n', 'mark') == 'words\n\n'
    assert own_verdict(f'words{one}\n{PASSED}\n', 'mark') == '{"a": 1}'
    assert own_verdict(f'{PASSED}\nkram\nwords\n', 'mark') == f'{PASSED}\nwords\n'
    for printed in (none + one, one + one, f'\nkram\n{one}{PASSED}\n', '\nkram\n\nkram\n'):
        assert own_verdict(printed, 'mark') == ''


@pytest.mark.parametrize('way', ['run', 'async', 'session'])
@pytest.mark.parametrize(
    'says', ['print("PASS")', 'print(json.dumps({"score": 1.0, "passed": True}, indent=2))']
)
def test_without_a_verdict_the_message_shows_the_line_to_print(
    local_dg: DeepGym, way: str, says: str
) -> None:
    env = Environment(task='t', verifier_code=verifier('script', f'{STARTS}; {says}'))
    result = graded(local_dg, way, env, 'pass')
    assert (result.score, result.error_type) == (0.0, 'solution_error')
    assert NOTE[:-1] in result.output
    assert 'on one line' in result.output
    assert 'print(json.dumps({"score": 1.0, "passed": True}))' in result.output
    shown = result.output.partition("stdout: '")[2]
    assert shown.startswith(('PASS', '{\\n'))  # and no mark of DeepGym's
