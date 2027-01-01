"""What the verifier's first process tells the host for a fork that becomes the answer. Only on
Linux can the fork do that itself, so these verifiers begin as on a Mac, which has no /proc."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import VerifierError
from deepgym.models import VerifierResult
from deepgym.sandbox import judge_verdict
from tests.test_answer_in_play import _MARK, _starts_two
from tests.test_what_an_answer_prints import _env, _only_linux

_ON_A_MAC = (
    'listed = os.listdir; '
    'mock.patch("os.listdir", lambda at: listed(at) if at == "/dev/fd" else []).start()'
)
_UNTIL_KILLED = 'pty.spawn(start, lambda _: os.kill(os.getpid(), 9))'
"""The verifier goes while the answer runs, as when it waits for that until the time is up."""
_THERE = 'os.chdir(os.path.dirname(path))'


def _printed(folder: Path, way: str, says: str = 'pass') -> tuple[str, int]:
    """What the host gets from a verifier that *says* something and then starts the answer in one
    *way*, and the code it exits with."""
    with _starts_two(folder, subprocess.PIPE, f'{_ON_A_MAC}; {says}', way) as run:
        printed = run.stdout.read()
    return printed, run.returncode


def _judged(folder: Path, way: str, says: str = 'pass') -> VerifierResult:
    printed, code = _printed(folder, way, says)
    return judge_verdict(printed, '', code, _MARK).verifier_result


@pytest.mark.parametrize('ends', ['sys.exit(1)', 'os._exit(1)'])
@pytest.mark.parametrize('way', ['in a terminal', 'fork and exec'])
def test_an_answer_gets_a_0_from_a_verifier_that_only_exits(
    tmp_path: Path, way: str, ends: str
) -> None:
    judged = _judged(tmp_path, way, f'printed_by(path); {ends}')
    assert (judged.score, judged.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize(
    'names',
    [
        'pass',
        'start[0] = start[0].encode()',
        'at, start[0] = os.path.split(start[0]); os.environ["PATH"] = "/nowhere:" + at',
        'del os.environ["PATH"]; start.insert(0, "env")',
        f'{_THERE}; os.symlink(start[0], "it"); start[0] = "./it"',
    ],
    ids=['by its path', 'in bytes', 'by PATH', 'without a PATH', 'from the working folder'],
)
def test_it_gets_one_if_the_verifier_ends_before_it_does(tmp_path: Path, names: str) -> None:
    judged = _judged(tmp_path, f'    {names}\n    {_UNTIL_KILLED}')
    assert (judged.score, judged.error_type) == (0.0, 'solution_error')


@pytest.mark.parametrize(
    'starts',
    [
        'pty.spawn(["/nowhere/python", path])',
        'pty.spawn(["nowhere-python", path])',
        'pty.spawn([path])',  # Nobody may execute it.
        f'{_THERE}; pty.spawn([])',
        f'{_THERE}; os.symlink(start[0], "it"); pty.spawn(["it"])',  # It is in no folder of PATH.
        'pty.spawn(["/bin/echo", "ready"])',
        'os.fork() and os.wait() or os.execv("/bin/echo", ["echo", "ready"])',
    ],
)
def test_the_host_hears_nothing_if_the_answer_has_not_run(tmp_path: Path, starts: str) -> None:
    printed, _ = _printed(tmp_path, f'    {starts}\n    os.write(1, b"went on"); os._exit(1)')
    assert 'went on' in printed and _MARK not in printed


@pytest.mark.parametrize('way', ['in a terminal', 'fork and exec'])
def test_a_verifier_that_ends_well_without_a_verdict_has_none(tmp_path: Path, way: str) -> None:
    with pytest.raises(VerifierError, match='did not produce valid JSON'):
        _judged(tmp_path, way, 'printed_by(path); sys.exit()')


def test_what_starts_later_is_told_by_a_line_as_ever(tmp_path: Path) -> None:
    """A verifier can need that, as it ends the one that the verifier has begun."""
    runs = 'printed_by(path); subprocess.run([sys.executable, path])'
    printed, _ = _printed(tmp_path, 'in a terminal', runs)
    assert f'looking at it \n{_MARK}\n42\n' in printed


def test_the_verifier_reads_nothing_of_it(local_dg: DeepGym) -> None:
    """Nor does it where its own stdout leads into a `tee` for good."""
    way = f"""
    {_ON_A_MAC}
    sys.stdout.flush()
    file = tempfile.NamedTemporaryFile('r')
    tee = subprocess.Popen(['tee', file.name], stdin=subprocess.PIPE)
    os.dup2(tee.stdin.fileno(), 1)
    pty.spawn(start)
    while not (text := file.read().replace('\\r', '')):
        time.sleep(0.01)
"""
    assert local_dg.run(_env(way), 'print(42)').score == 1.0


@_only_linux
@pytest.mark.parametrize('way', ['in a terminal', 'fork and exec'])
def test_on_linux_the_fork_alone_tells_it(tmp_path: Path, way: str) -> None:
    runs = 'printed_by(path); sys.exit(1)'
    with _starts_two(tmp_path, subprocess.PIPE, runs, way) as run:
        assert run.stdout.read().count(_MARK) == 1
