"""Whose fault a failure is comes out the same on every path that grades a solution.

The scenarios walk the outcome table in deepgym/solution_runtime.py: everything the
solution does wrong, or a resource it exhausts once it runs, is a judged 0 (error_type
solution_error, or solution_timeout for a hang past its time limit); the runtime failing
its preflight or launch before any solution code runs, or the verifier failing first, has
no verdict; and a crash never keeps a score printed before it. That must hold for every
verifier shape and auto detection, sync and async runs, and session step and final
verifiers. These run locally; test_sandboxes_live.py reruns them on every sandbox provider
it can reach, through its own ``mode`` fixture. A stand-in for Daytona checks the sync and
async Daytona clients date a hang alike without one.
"""

import asyncio
import contextlib
import json
import textwrap
import time
import types
from collections.abc import Callable

import pytest

from deepgym import AsyncDeepGym, DeepGym
from deepgym.exceptions import DeepGymError, VerifierError
from deepgym.models import Action, Environment, MultiTurnEnvironment, RunResult
from deepgym.sandbox import error_result
from deepgym.session import Session

GOOD = 'def double(n):\n    return 2 * n\n'
RAISES = 'def double(n):\n    raise ValueError("solution bug")\n'
HANGS = 'def double(n):\n    while True:\n        pass\n'
# Garbage on the pipe the runtime answers through (the only writable pipe it holds).
_SCRIBBLE = (
    'import os, stat\n\n'
    'def double(n):\n'
    '    for fd in range(3, 64):\n'
    '        try:\n'
    '            if stat.S_ISFIFO(os.fstat(fd).st_mode):\n'
    '                os.write(fd, b"not json\\n")\n'
    '        except OSError:\n'
    '            pass\n'
    '    return 2 * n\n'
)
# Uses the answer (+ 0), so garbage from the solution crashes the verifier's own code.
_CALL = 'from deepgym_solution import load_solution\nok = load_solution({path}).double(2) + 0 == 4'
_LOAD = 'from deepgym_solution import load_solution\nload_solution({path})\n'
_PRINT_THEN_CRASH = (
    'import json\nprint(json.dumps({"score": 0.75, "passed": False}), flush=True)\n'
    'raise RuntimeError("verifier bug")'
)
# A partial line left unterminated must not swallow the crash report printed after it.
_PRINT_PARTIAL_LINE_THEN_CRASH = _PRINT_THEN_CRASH.replace(
    'raise', 'print("checking", end="", flush=True)\nraise'
)
# Once the solution has run, a resource it exhausted makes the verifier's own I/O fail.
_EXHAUSTED = '\nimport errno\nraise {error}(errno.{code}, "exhausted")'
# A later launch, after the solution ran, finds the disk full.
_LATER_LAUNCH_ON_A_FULL_DISK = (
    'import errno, deepgym_solution as runtime\n'
    'runtime.load_solution({path}).double(2)\n'
    'def full(*args, **kwargs):\n'
    '    raise OSError(errno.ENOSPC, "No space left on device")\n'
    'runtime._scratch_dir = full\n'
    'runtime.run_solution({path})\n'
    'ok = True'
)
# The sandbox is short of space before the solution runs: the preflight's to catch.
_DISK_ALREADY_FULL = (
    'import os\n'
    'os.statvfs = lambda path: os.statvfs_result((4096, 4096, 100, 0, 0, 100, 0, 0, 0, 255))\n'
)
# The verifier's own isolation launcher can't be found, or can't start code.
_LAUNCHER = (
    'import json, deepgym_solution as runtime\n'
    'runtime._TOLD["DEEPGYM_ISOLATION"] = json.dumps({{"kind": "user", "prefix": ["{0}"]}})\n'
)

ZERO = 'judged_zero:solution_error'
"""A solution fault: a judged 0, a model fault."""

# Verifier statements over a solution at {path}, ending with `ok` set (or a crash), the
# solution they grade, and the outcome every path must give: one row per outcome in the
# table in deepgym/solution_runtime.py.
SCENARIOS = {
    'works': (_CALL, GOOD, 'pass'),
    # Solution faults: a judged 0.
    'solution_raises': (_CALL, RAISES, ZERO),
    'solution_exits': (_CALL, 'import os\n\ndef double(n):\n    os._exit(3)\n', ZERO),
    'solution_exits_early': (_CALL, 'import os\nos._exit(0)\n', ZERO),
    'solution_is_killed': (
        _CALL,
        'import os, signal\n\ndef double(n):\n    os.kill(os.getpid(), signal.SIGKILL)\n',
        ZERO,
    ),
    'solution_hangs': (_CALL, HANGS, 'judged_zero:solution_timeout'),
    'solution_runs_out_of_memory': (
        _CALL,
        'def double(n):\n    raise MemoryError("out of memory")\n',
        ZERO,
    ),
    'solution_returns_garbage': (_CALL, 'def double(n):\n    return "four"\n', ZERO),
    'solution_breaks_the_protocol': (_CALL, _SCRIBBLE, ZERO),
    'solution_closes_its_pipe': (
        _CALL,
        'import os\nos.closerange(3, 64)\n\ndef double(n):\n    return 2 * n\n',
        ZERO,
    ),
    'solution_exhausts_the_disk': (
        _CALL + _EXHAUSTED.format(error='OSError', code='ENOSPC'),
        GOOD,
        ZERO,
    ),
    'solution_exhausts_inodes': (
        _CALL + _EXHAUSTED.format(error='OSError', code='EDQUOT'),
        GOOD,
        ZERO,
    ),
    'solution_exhausts_processes': (
        _CALL + _EXHAUSTED.format(error='BlockingIOError', code='EAGAIN'),
        GOOD,
        ZERO,
    ),
    'solution_exhausts_file_descriptors': (
        _CALL + _EXHAUSTED.format(error='OSError', code='EMFILE'),
        GOOD,
        ZERO,
    ),
    'later_launch_on_a_full_disk': (_LATER_LAUNCH_ON_A_FULL_DISK, GOOD, ZERO),
    'crash_after_the_solution_runs': (_LOAD + _PRINT_THEN_CRASH, GOOD, ZERO),
    'partial_line_then_crash': (_LOAD + _PRINT_PARTIAL_LINE_THEN_CRASH, GOOD, ZERO),
    # Infra, or the verifier failing before the solution runs: no verdict.
    'disk_full_before_the_solution_runs': (_DISK_ALREADY_FULL + _CALL, GOOD, 'no_verdict'),
    'launcher_is_missing': (_LAUNCHER.format('/nonexistent/launcher') + _CALL, GOOD, 'no_verdict'),
    'launcher_cannot_start_code': (_LAUNCHER.format('/bin/false') + _CALL, GOOD, 'no_verdict'),
    'setup_fails_first': (f'open("/nonexistent/cases.json").read()\n{_CALL}', GOOD, 'no_verdict'),
    'crash_before_the_solution_runs': (_PRINT_THEN_CRASH, GOOD, 'no_verdict'),
}
# A session's final verifier runs once the agent has acted, and the agent shares the disk:
# a full disk is its judged 0 there (see Session.score).
FINAL_VERIFIER_OUTCOMES = {
    'disk_full_before_the_solution_runs': 'judged_zero:policy_sandbox_failure',
}
# (verifier shape, Environment.verifier_mode): each shape named, and found by auto detection.
SHAPES = [
    ('script', 'script'),
    ('script', 'auto'),
    ('verify_function', 'verify_function'),
    ('verify_function', 'auto'),
    ('body', 'body'),
    ('body', 'auto'),
]


@pytest.fixture(scope='module')
def mode() -> str:
    """Where runs happen; test_sandboxes_live.py overrides this with each provider."""
    return 'local'


def _outcome(result: RunResult) -> str:
    if not result.has_verdict:
        return 'no_verdict'
    if result.passed and result.score == 1.0:
        return 'pass'
    if (result.score, result.passed) != (0.0, False):
        return str(result)
    return 'judged_zero' + (f':{result.error_type}' if result.error_type else '')


def _single_turn(statements: str, shape: str) -> str:
    """The verifier *statements* (over solution_path) as a verifier of *shape*."""
    body = statements.replace('{path}', 'solution_path') + '\nreturn 1.0 if ok else 0.0'
    if shape == 'body':
        return body
    return _with_main(
        f'def verify(solution_path, test_cases_path=None):\n{textwrap.indent(body, "    ")}\n',
        shape,
    )


def _with_main(verify: str, shape: str) -> str:
    """*verify* (a verify_function verifier), with a main block that reports it if *shape*
    is a script."""
    if shape != 'script':
        return verify
    return (
        f'import json, sys\n\n{verify}\n'
        'if __name__ == "__main__":\n'
        '    score = verify(sys.argv[1])\n'
        '    print(json.dumps({"score": score, "passed": score == 1.0}))\n'
        '    sys.exit(0 if score == 1.0 else 1)\n'
    )


def _session_verifier(statements: str) -> str:
    """The verifier *statements* as a session verifier grading the agent's agent.py."""
    return (
        statements.replace('{path}', '"agent.py"')
        + '\nimport json\nprint(json.dumps({"score": float(ok), "passed": ok}))\n'
    )


def _grade(mode: str, use_async: bool, env: Environment, solution: str) -> RunResult:
    """Grade *solution* as a caller would: a run that raises gets no verdict."""
    try:
        if use_async:
            return asyncio.run(AsyncDeepGym(mode=mode).run(env, solution))
        return DeepGym(mode=mode).run(env, solution)
    except DeepGymError as exc:
        return error_result(exc)


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize(('shape', 'verifier_mode'), SHAPES, ids=[f'{s}-{m}' for s, m in SHAPES])
@pytest.mark.parametrize('scenario', sorted(SCENARIOS))
def test_single_runs_attribute_failures_alike(
    mode: str, scenario: str, shape: str, verifier_mode: str, use_async: bool
) -> None:
    statements, solution, expected = SCENARIOS[scenario]
    env = Environment(
        task='t',
        verifier_code=_single_turn(statements, shape),
        verifier_mode=verifier_mode,
        case_timeout=1,
    )

    assert _outcome(_grade(mode, use_async, env, solution)) == expected


# A verifier that leaves a solution's timeout to the harness, as reported against main.
_TIMEOUT_REPRO = (
    'from deepgym_solution import load_solution\n\n\n'
    'def verify(p, t=None):\n'
    '    return float(load_solution(p).solve() == 42)\n'
)
_TIMEOUT_REPRO_MODES = {
    'verify_function': _TIMEOUT_REPRO,
    'auto': _TIMEOUT_REPRO,
    'script': _with_main(_TIMEOUT_REPRO, 'script'),
    'body': 'from deepgym_solution import load_solution\n'
    'return float(load_solution(solution_path).solve() == 42)\n',
}


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize('verifier_mode', sorted(_TIMEOUT_REPRO_MODES))
def test_an_uncaught_solution_timeout_is_a_judged_zero(
    mode: str, verifier_mode: str, use_async: bool
) -> None:
    env = Environment(
        task='t',
        verifier_code=_TIMEOUT_REPRO_MODES[verifier_mode],
        verifier_mode=verifier_mode,
        case_timeout=1,
    )

    result = _grade(mode, use_async, env, 'def solve():\n    while True:\n        pass\n')

    assert (result.score, result.has_verdict, result.error_type) == (0.0, True, 'solution_timeout')


# Stuck on what the solution gave it (a regex it made backtrack, say) past the run's limit.
_STUCK_VERIFIER = (
    'import sys\n\nif __name__ == "__main__":\n    open(sys.argv[1]).read()\n'
    '    while True:\n        pass\n'
)


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
def test_a_verifier_stuck_on_the_solutions_output_is_a_judged_zero(
    mode: str, use_async: bool
) -> None:
    env = Environment(task='t', verifier_code=_STUCK_VERIFIER, verifier_mode='script', timeout=1)

    result = _grade(mode, use_async, env, GOOD)

    assert (result.score, result.has_verdict, result.error_type) == (0.0, True, 'solution_timeout')


_STAGE = '/tmp/tmp.stage'
"""Where a non-root Daytona user's uploads wait for root to move them into place."""


def _daytona(
    monkeypatch: pytest.MonkeyPatch,
    use_async: bool,
    verify: Callable[[str, dict, int], object],
    *,
    root: bool = True,
) -> list[str]:
    """Make every client use a stand-in for Daytona, sync or async, whose image runs
    commands as root, or else as a passwordless sudoer (*root* False). *verify* answers the
    verifier's command, given its env and how long Daytona waits for it. Returns the paths
    uploads were written to. Needs no daytona package."""
    uploads: list[str] = []

    def exec_(command: str, *, env: dict | None = None, timeout: int, **_: object) -> object:
        if 'DEEPGYM_LIMIT' in command:
            return verify(command, env or {}, timeout)
        as_root = root or command.startswith('/usr/bin/sudo -n -E ')
        if 'useradd' in command:  # the judge's setup: its uid, the solver's ids, python, netns
            output = f'{0 if as_root else 1000} 999 987 /usr/bin/python3 1'
        else:  # the root probe; '' for root moving a staged upload into place
            output = ('root' if as_root else _STAGE) if 'id -u' in command else ''
        return types.SimpleNamespace(exit_code=0, result=output)

    async def exec_async(command: str, **kwargs: object) -> object:
        return exec_(command, **kwargs)

    async def upload_async(content: bytes, path: str) -> None:
        uploads.append(path)

    async def delete_async(sandbox: object) -> None:
        pass

    async def create_async(params: object) -> object:
        return types.SimpleNamespace(
            id='daytona-async',
            process=types.SimpleNamespace(exec=exec_async),
            fs=types.SimpleNamespace(upload_file=upload_async),
        )

    box = types.SimpleNamespace(
        id='daytona',
        process=types.SimpleNamespace(exec=exec_),
        fs=types.SimpleNamespace(upload_file=lambda content, path: uploads.append(path)),
    )
    sync_client = types.SimpleNamespace(
        create=lambda params, timeout: box, delete=lambda box, wait: None
    )
    async_client = types.SimpleNamespace(create=create_async, delete=delete_async)
    monkeypatch.setattr(DeepGym, '_init_daytona', staticmethod(lambda *args: sync_client))
    monkeypatch.setattr(AsyncDeepGym, '_init_daytona', staticmethod(lambda *args: async_client))
    params = types.SimpleNamespace(model_copy=lambda update: params)  # what create() is given
    for module in ('deepgym.sandboxes.daytona.sandbox', 'deepgym.async_core'):
        monkeypatch.setattr(f'{module}.create_params', lambda env: params)
    return uploads


def _hang(announced: bool, clock: list[float]) -> Callable[[str, dict, int], object]:
    """A verifier that prints the consulted mark if *announced*, then hangs. As on Daytona,
    a command under coreutils ``timeout`` returns what it printed with exit 124; one that
    isn't hits Daytona's own timeout, which returns nothing (an error here, which has no
    verdict either way). Either way *clock* moves on by how long Daytona waited."""

    def verify(command: str, env: dict, timeout: int) -> object:
        clock[0] += timeout
        if '/usr/bin/timeout' not in command:
            raise RuntimeError('Daytona stopped waiting; nothing it printed came back')
        printed = f'{env["DEEPGYM_CONSULTED"]}\n' if announced else 'loading fixtures\n'
        return types.SimpleNamespace(exit_code=124, result=printed)

    return verify


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
@pytest.mark.parametrize(
    ('announced', 'expected'),
    [(False, 'no_verdict'), (True, 'judged_zero:solution_timeout')],
    ids=['before_the_solution_runs', 'after_the_solution_runs'],
)
def test_daytona_dates_a_hang_alike(
    monkeypatch: pytest.MonkeyPatch, announced: bool, expected: str, use_async: bool
) -> None:
    clock = [0.0]
    real_monotonic = time.monotonic
    monkeypatch.setattr(time, 'monotonic', lambda: real_monotonic() + clock[0])
    _daytona(monkeypatch, use_async, _hang(announced, clock))
    env = Environment(task='t', verifier_code=_single_turn(_CALL, 'body'))

    assert _outcome(_grade('daytona', use_async, env, HANGS)) == expected


@pytest.mark.parametrize('use_async', [False, True], ids=['sync', 'async'])
def test_daytona_judges_as_root_when_the_image_user_is_not(
    monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    """The judge must be root to launch the solution through setpriv, which keeps the start
    handshake. Through sudo the handshake is lost, so a launcher that hangs before the
    solution's Python starts would pass for a solution that timed out (a judged 0) instead
    of a launch failure (no verdict)."""
    launches: list[list[str]] = []

    def verify(command: str, env: dict, timeout: int) -> object:
        launches.append(json.loads(env['DEEPGYM_ISOLATION'])['prefix'])
        return types.SimpleNamespace(exit_code=0, result='{"score": 1.0, "passed": true}\n')

    uploads = _daytona(monkeypatch, use_async, verify, root=False)
    env = Environment(task='t', verifier_code='return 1.0')

    assert _outcome(_grade('daytona', use_async, env, GOOD)) == 'pass'
    assert launches and 'sudo' not in launches[0]
    # The judge's tree is root's, so uploads wait in the user's staging directory.
    assert uploads and all(path.startswith(f'{_STAGE}/') for path in uploads)


def _write_agent(code: str) -> Action:
    return Action(action_type='write_file', path='agent.py', content=code)


def _session_env(solution: str, **verifiers: str) -> MultiTurnEnvironment:
    """A two-step episode; a hanging solution gets a short step limit, which bounds the code
    a session verifier loads, so the test stays quick."""
    limit = 2 if solution is HANGS else 30
    return MultiTurnEnvironment(task='t', max_steps=2, timeout_per_step=limit, **verifiers)


def _skip_unless_it_loads_code(session: Session, expected: str) -> None:
    """Every judged outcome here needs the session verifier to load the agent's code, which
    SandboxBackend allows only on images with sudo (see its docstring)."""
    if expected != 'no_verdict' and getattr(session._backend, '_runtime_env', None) == {}:
        pytest.skip("no sudo in this image, so session verifiers can't load the agent's code")


@pytest.mark.parametrize('scenario', sorted(SCENARIOS))
def test_final_verifiers_attribute_failures_alike(mode: str, scenario: str) -> None:
    statements, agent_code, expected = SCENARIOS[scenario]
    expected = FINAL_VERIFIER_OUTCOMES.get(scenario, expected)
    env = _session_env(agent_code, final_verifier_code=_session_verifier(statements))

    with DeepGym(mode=mode).session(env) as session:
        session.start()
        _skip_unless_it_loads_code(session, expected)
        session.step(_write_agent(agent_code))
        try:
            result = session.score()
        except DeepGymError as exc:
            result = error_result(exc)

    assert _outcome(result) == expected


@pytest.mark.parametrize('scenario', sorted(SCENARIOS))
def test_step_verifiers_attribute_failures_alike(mode: str, scenario: str) -> None:
    statements, agent_code, expected = SCENARIOS[scenario]
    env = _session_env(agent_code, step_verifier_code=_session_verifier(statements))

    with DeepGym(mode=mode).session(env) as session:
        session.start()
        _skip_unless_it_loads_code(session, expected)
        with contextlib.suppress(VerifierError):
            session.step(_write_agent(agent_code))
        rewards = session.trajectory.step_rewards
        unjudged = session.done and not session.score().has_verdict

    outcome = {(): 'no_verdict', (1.0,): 'pass', (0.0,): 'judged_zero'}.get(tuple(rewards))
    if outcome == 'judged_zero' and (error := (session.step_verdict or {}).get('error_type')):
        outcome += f':{error}'
    assert outcome == expected
    assert unjudged is (expected == 'no_verdict')
