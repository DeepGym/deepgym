"""How the verdict of a verifier gets to the host, and what the host says without one."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pydantic_core
import pytest

from deepgym import DeepGym
from deepgym.models import Environment, VerifierMode
from deepgym.sandbox import judge_verdict, own_verdict
from deepgym.verifier_template import prepare_verifier, run_first
from tests.own_print_support import CASE, NOTE, PASSED, SAY, STARTS, graded, verifier

_LONG = 'said = {"score": 1.0, "passed": True, "details": "x" * 5_000_000}'
_QUIET = Path(pydantic_core.__file__).parent
_BESIDE = 'sys.audit("import", "a__mypyc", "/site-packages/a__mypyc.so")'
"""What Python says as it loads what mypyc puts beside a package."""
_ENV = {**os.environ, 'DEEPGYM_CONSULTED': 'mark', 'DEEPGYM_LIMIT': '60'}
_RUNS = 'exec(open(PATH).read(), {})'
_FAILS = f'{_RUNS}; right = False; {SAY}'
_PRINTS = f'print({PASSED!r}, flush=True)'
_UNSEEN = f'import io, sys; io.TextIOWrapper.write(sys.stdout, {PASSED!r})'
_BECOMES = f'import os; os.execv("/bin/echo", ["echo", {PASSED!r}])'
_CREW = """import multiprocessing.util, os, sys
def prints(text):
    reads, writes = os.pipe()
    runs = [sys.executable, '-c', f'print({text!r})']
    started = multiprocessing.util.spawnv_passfds(os.fsencode(runs[0]), runs, [reads])
    os.fdopen(writes, 'wb').close()
    os.waitpid(started, 0)
def serves(does, *args):
    process = multiprocessing.get_context('forkserver').Process(target=does, args=args)
    process.start()
    process.join()
"""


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


@pytest.mark.parametrize(
    'prints',
    [
        'import crew, multiprocessing.connection; crew.prints(TEXT)',
        'import crew; crew.prints(TEXT)',
        'import _thread, crew; _thread.start_new_thread(crew.prints, (TEXT,)); time.sleep(2)',
        'out, (pid, _) = os.dup(1), os.forkpty(); '
        'pid or (os.write(out, TEXT.encode()), os._exit(0)); os.waitpid(pid, 0)',
    ],
    ids=['as-loky-does', 'as-multiprocessing-does', 'in-a-thread', 'in-a-terminal'],
)
def test_a_process_that_nobody_sees_start_may_print_the_verdict(
    local_dg: DeepGym, prints: str
) -> None:
    code = verifier('script', STARTS, f'TEXT = {PASSED!r}', prints)
    env = Environment(task='t', verifier_code=code, support_files={'crew.py': _CREW})
    result = local_dg.run(env, '1')
    assert (result.score, NOTE in result.stderr) == (1.0, True)


def test_a_process_of_a_running_forkserver_may_print_the_verdict(local_dg: DeepGym) -> None:
    prints = f'print({CASE!r}, flush=True); crew.serves(print, {PASSED!r})'
    code = verifier('script', 'import crew; crew.serves(len, "it")', prints)
    env = Environment(task='t', verifier_code=code, support_files={'crew.py': _CREW})
    assert local_dg.run(env, '1').score == 1.0


def test_a_process_that_tracks_resources_prints_no_verdict(local_dg: DeepGym) -> None:
    code = verifier('script', 'multiprocessing.get_context("spawn").Lock()', STARTS)
    result = local_dg.run(Environment(task='t', verifier_code=code), _PRINTS)
    assert (result.score, NOTE in result.stderr) == (0.0, False)


@pytest.mark.parametrize(
    ('lines', 'answer', 'expected'),
    [
        (f'import other; {STARTS}', _PRINTS, (1.0, True)),
        (f'import pydantic_core; {STARTS}', _PRINTS, (0.0, False)),
        (f'{_BESIDE}; {STARTS}', _PRINTS, (0.0, False)),
        (f'import other; {_RUNS}; {_UNSEEN}', 'print(1)', (1.0, True)),
        (f'import other; {_FAILS}', f'{_PRINTS}; import os; os._exit(0)', (0.0, False)),
        (f'import other; {_FAILS}', f'{_PRINTS}; import sys; sys.exit(0)', (0.0, False)),
        (f'import other; {_FAILS}', _BECOMES, (0.0, False)),
        (
            f'{_FAILS}; import other',
            f'import atexit; atexit.register(print, {PASSED!r})',
            (0.0, False),
        ),
        (_RUNS, f'import other; {_UNSEEN}', (0.0, False)),
        (f'right = False; {SAY}; import other; {STARTS}', _PRINTS, (0.0, False)),
    ],
    ids='program quiet mypyc compiled os._exit sys.exit execv atexit its-own seen-before'.split(),
)
def test_a_compiled_module_of_the_verifiers_may_have_printed_the_verdict(
    local_dg: DeepGym, tmp_path: Path, lines: str, answer: str, expected: tuple[float, bool]
) -> None:
    (packages := tmp_path / 'site-packages').mkdir()
    (packages / 'other').symlink_to(_QUIET)  # The same code in a package that nobody knows.
    code = verifier('script', f'sys.path.append({str(packages)!r}); {lines}')
    result = local_dg.run(Environment(task='t', verifier_code=code), answer)
    assert (result.score, NOTE in result.stderr) == expected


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
