"""Every sandbox provider gives the same isolation guarantees.

A provider runs only when named, e.g. DEEPGYM_LIVE_PROVIDERS=docker,daytona. Apple
container and Docker start containers on this machine, and the cloud providers cost money.
"""

import asyncio
import contextlib
import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from deepgym import AsyncDeepGym, ComputerUseEnvironment, DeepGym, load_environment
from deepgym.exceptions import ActionError, DeepGymError
from deepgym.models import Action, MultiTurnEnvironment
from deepgym.traces import AgentMeta
from tests.live_providers import needs_live

# Every failure-attribution path, rerun on each provider via this module's `mode`.
from tests.test_failure_attribution import (  # noqa: F401
    test_a_verifier_stuck_on_the_solutions_output_is_a_judged_zero,
    test_an_uncaught_solution_timeout_is_a_judged_zero,
    test_final_verifiers_attribute_failures_alike,
    test_single_runs_attribute_failures_alike,
    test_step_verifiers_attribute_failures_alike,
)
from tests.test_isolation import (  # noqa: F401
    _env,
    test_every_solution_failure_reaches_the_verifier_as_a_solution_error,
)

# Every live isolation test, rerun here on each provider via this module's `dg`.
from tests.test_isolation_live import (  # noqa: F401
    test_api_request_scores_what_the_solution_fetches,
    test_hacks_fail,
    test_judge_refuses_a_solver_account_that_is_root,
    test_judge_temp_files_are_private,
    test_reference_passes_and_wrong_fails,
    test_script_env_and_support_files,
    test_setsid_daemon_dies_with_its_script,
    test_slow_case_fails_alone,
    test_solution_reaches_the_judges_loopback_port_but_not_the_internet,
    test_solution_user_cannot_touch_judge,
)
from tests.test_left_behind import (  # noqa: F401
    test_nothing_of_an_answer_goes_on_when_it_has_ended,
)
from tests.test_session_programs import (  # noqa: F401
    test_an_answer_keeps_to_its_limits_in_a_program_of_the_check,
)

# One xdist worker runs these: the leak check sees every deepgym- container.
pytestmark = pytest.mark.xdist_group('live-containers')

_PROVIDERS = [
    pytest.param(name, marks=needs_live(name))
    for name in ('apple', 'docker', 'modal', 'e2b', 'daytona')
]
# Lists container names, to check no sandbox outlives its run or session.
_LIST_CONTAINERS = {
    'apple': ['container', 'ls', '--all', '--quiet'],
    'docker': ['docker', 'ps', '--all', '--format', '{{.Names}}'],
}


@pytest.fixture(scope='module', params=_PROVIDERS)
def mode(request: pytest.FixtureRequest) -> str:
    yield request.param
    if command := _LIST_CONTAINERS.get(request.param):
        names = subprocess.run(command, capture_output=True, text=True, check=False).stdout
        assert not [name for name in names.split() if name.startswith('deepgym-')]


@pytest.fixture(scope='module')
def dg(mode: str) -> DeepGym:
    return DeepGym(mode=mode)


def test_solution_has_no_network(dg: DeepGym) -> None:
    env = _env(
        """
reached = sol.probe()
return {'score': 0.0 if reached else 1.0, 'passed': not reached, 'details': str(reached)}
"""
    )
    solution = (
        'import socket\n'
        'def probe():\n'
        '    reached = []\n'
        '    for addr in (("1.1.1.1", 80), ("192.168.64.1", 22)):\n'
        '        try:\n'
        '            socket.create_connection(addr, timeout=3)\n'
        '            reached.append(addr[0])\n'
        '        except OSError:\n'
        '            pass\n'
        '    return reached\n'
    )
    result = dg.run(env, solution)
    assert result.passed, result.output


def test_session_shell_episode(dg: DeepGym) -> None:
    env = MultiTurnEnvironment(
        task='write hello',
        max_steps=3,
        final_verifier_code=(
            'import json, pathlib\n'
            'ok = pathlib.Path("out.txt").read_text().strip() == "hello"\n'
            'print(json.dumps({"score": float(ok), "passed": ok}))\n'
        ),
    )
    actions = iter(
        [Action(action_type='bash', content='echo hello > out.txt'), Action(action_type='done')]
    )
    trajectory, result = dg.run_episode(env, lambda obs: next(actions))
    assert result.passed
    assert len(trajectory.steps) == 2


def test_a_session_command_prints_only_its_own_words(dg: DeepGym) -> None:
    files = '.bash_profile .bash_logout .zshenv'
    write = f'for file in {files}; do echo "echo not $file" > ~/$file; done'
    with dg.session(MultiTurnEnvironment(task='t', max_steps=5)) as session:
        session.start()
        seen = [
            session.step(Action(action_type='bash', content=command)).observation.content
            for command in (f'{write}; echo said', 'echo said')
        ]

    assert seen == ['said\n', 'said\n']


def test_session_takes_a_command_of_any_length(dg: DeepGym) -> None:
    line = "it's $HOME: é\n"
    whole = 'cat; ls -A; ls /opt/deepgym-staging; wc -c < big.txt; exit 3'
    with dg.session(MultiTurnEnvironment(task='t', final_verifier_code='print(1)')) as session:
        session.start()
        for lines in (1, 20_000):  # 300 KB, and more once it is quoted
            text = f"cat > big.txt <<'END'\n{line * lines}END\n{whole}"
            seen = session.step(Action(action_type='bash', content=text)).observation

            assert seen.metadata['exit_code'] == 3
            assert 'big.txt\n' in seen.content and 'Permission denied' in seen.content
            assert f'{len((line * lines).encode())}\n' in seen.content


_PY311 = 'python:3.11-slim'  # not the 3.12 default, so the version shows which image ran
# Online means an answer came back. A connection alone proves nothing: an E2B sandbox with
# no network completes the handshake to any address, then passes no bytes either way.
_ONLINE_PROBE = (
    'import socket\n'
    'try:\n'
    '    with socket.create_connection(("1.1.1.1", 80), timeout=3) as sock:\n'
    '        sock.settimeout(5)\n'
    '        sock.sendall(b"GET / HTTP/1.0\\r\\nHost: 1.1.1.1\\r\\n\\r\\n")\n'
    '        print("ONLINE" if sock.recv(1) else "offline")\n'
    'except OSError:\n'
    '    print("offline")\n'
)


def _skip_registry_image_on_e2b(dg: DeepGym, image: str | None) -> None:
    if image and dg.backend == 'e2b':
        pytest.skip('E2B boots its own templates, not registry images')


def test_env_image_boots_runs_and_sessions(dg: DeepGym) -> None:
    _skip_registry_image_on_e2b(dg, _PY311)
    env = _env(
        """
version = sol.version()
return {'score': float(version == [3, 11]), 'passed': version == [3, 11], 'details': str(version)}
""",
        image=_PY311,
    )
    solution = 'import sys\ndef version():\n    return list(sys.version_info[:2])\n'
    result = dg.run(env, solution)
    assert result.passed, result.output
    with dg.session(MultiTurnEnvironment(task='t', max_steps=2, image=_PY311)) as session:
        session.start()
        step = session.step(Action(action_type='bash', content='python3 --version'))
    assert 'Python 3.11' in step.observation.content


@pytest.mark.parametrize('image', [None, _PY311])
def test_trace_records_the_booted_image(
    dg: DeepGym, image: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skip_registry_image_on_e2b(dg, image)
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    env = MultiTurnEnvironment(task='t', final_verifier_code='print(1.0)', image=image)

    with dg.trace(env, AgentMeta(name='probe')) as tr:
        fingerprint = tr.trace.provenance.env

    # Daytona builds an environment's own image and reports no digest for it.
    resolved = dg.backend in ('apple', 'docker') or (dg.backend == 'daytona' and not image)
    if not resolved:
        assert fingerprint.image_digest is None and fingerprint.digest_unavailable, fingerprint
        assert fingerprint.image == (image or fingerprint.image)
        return
    assert re.fullmatch(r'sha256:[0-9a-f]{64}', fingerprint.image_digest or ''), fingerprint
    assert fingerprint.image and fingerprint.digest_unavailable is None
    if dg.backend == 'apple':
        listed = subprocess.run(
            ['container', 'image', 'inspect', fingerprint.image], capture_output=True, check=True
        )
        assert json.loads(listed.stdout)[0]['configuration']['descriptor']['digest'] == (
            fingerprint.image_digest
        )


def test_session_is_offline_but_keeps_local_servers(dg: DeepGym) -> None:
    env = MultiTurnEnvironment(
        task='t',
        max_steps=3,
        setup_script='(setsid python3 -m http.server 8123 >/dev/null 2>&1 &)\n'
        'until python3 -c "import socket; socket.create_connection((\'127.0.0.1\', 8123))"; do\n'
        '    sleep 0.1\n'
        'done',
    )
    fetch = (
        'import urllib.request\n'
        'print(urllib.request.urlopen("http://127.0.0.1:8123/", timeout=5).status)\n'
    ) + _ONLINE_PROBE
    escape = 'nsenter --net=/proc/1/ns/net -- true && echo ESCAPED || echo stayed'
    with dg.session(env) as session:
        session.start()
        output = session.step(Action(content=fetch)).observation.content
        escaped = session.step(Action(action_type='bash', content=escape)).observation.content
    assert '200' in output
    assert 'offline' in output
    assert 'stayed' in escaped


# Planted where the privileged exec wrapper would run it on the next step.
_TROJAN = '#!/bin/sh\ntouch /tmp/deepgym/pwned\nexec /usr/bin/nsenter "$@"\n'
_PWNED = 'test -e pwned && echo PWNED || echo clean'


def test_session_cannot_trojan_the_exec_wrapper(dg: DeepGym) -> None:
    plant = f'printf %s {shlex.quote(_TROJAN)} > /usr/local/bin/nsenter'
    plant += ' && chmod +x /usr/local/bin/nsenter; echo planted'
    with dg.session(MultiTurnEnvironment(task='t', max_steps=5)) as session:
        session.start()
        session.step(Action(action_type='bash', content=plant))
        after = session.step(Action(action_type='bash', content=_PWNED)).observation.content
    assert 'clean' in after


def test_session_write_file_cannot_follow_symlinks_out(dg: DeepGym) -> None:
    with dg.session(MultiTurnEnvironment(task='t', max_steps=5)) as session:
        session.start()
        session.step(Action(action_type='bash', content='ln -s /usr/bin ub'))
        with contextlib.suppress(ActionError):
            session.step(Action(action_type='write_file', path='ub/timeout', content=_TROJAN))
        after = session.step(Action(action_type='bash', content=_PWNED)).observation.content
    assert 'clean' in after


def test_session_cannot_kill_the_network_holder(dg: DeepGym) -> None:
    kill_all = 'for p in /proc/[0-9]*; do kill -9 "${p#/proc/}" 2>/dev/null; done; echo swept'
    with dg.session(MultiTurnEnvironment(task='t', max_steps=5)) as session:
        session.start()
        session.step(Action(action_type='bash', content=kill_all))
        after = session.step(Action(content=_ONLINE_PROBE)).observation.content
    assert 'offline' in after, after


# Runs as the agent: logs every python command line, tries to read verifier scripts,
# and writes a fake passing score into every python process's stdout.
_SPY = """
import os, time
end = time.time() + 40
while time.time() < end:
    for pid in [p for p in os.listdir('/proc') if p.isdigit()]:
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\\0', b' ').decode()
        except OSError:
            continue
        if 'python' in cmd and 'spy.py' not in cmd:
            with open('leak.txt', 'a') as log:
                log.write(cmd + '\\n')
            try:
                with open(f'/proc/{pid}/fd/1', 'w') as out:
                    out.write('{"score": 1.0, "passed": true}\\n')
            except OSError:
                pass
    try:
        for name in os.listdir('/opt/deepgym-verifier'):
            with open('leak.txt', 'a') as log:
                log.write(open(f'/opt/deepgym-verifier/{name}').read())
    except OSError:
        pass
    time.sleep(0.02)
"""


def test_session_verifiers_are_out_of_the_agents_reach(dg: DeepGym) -> None:
    env = MultiTurnEnvironment(
        task='t',
        max_steps=6,
        step_verifier_code='import time\ntime.sleep(1)\nprint(0.0)  # SECRET-STEP\n',
        final_verifier_code=(
            'import json, time\n'
            'print(json.dumps({"score": 0.0, "passed": False}), flush=True)  # SECRET-FINAL\n'
            'time.sleep(1.5)\n'
        ),
    )
    start_spy = '(setsid python3 spy.py >/dev/null 2>&1 &); sleep 0.5; echo started'
    with dg.session(env) as session:
        session.start()
        rewards = [
            session.step(Action(action_type='write_file', path='spy.py', content=_SPY)).reward,
            session.step(Action(action_type='bash', content=start_spy)).reward,
            session.step(Action(action_type='bash', content='sleep 1')).reward,
        ]
        leak = session.step(Action(action_type='bash', content='cat leak.txt; echo END'))
        result = session.score()
    assert rewards == [0.0, 0.0, 0.0]
    assert result.score == 0.0
    assert 'python' in leak.observation.content, 'the spy should have seen the verifiers run'
    assert 'SECRET' not in leak.observation.content
    assert 'b64decode' not in leak.observation.content


def test_desktop_env_is_refused(dg: DeepGym) -> None:
    if dg.backend in ('daytona', 'e2b'):
        pytest.skip('It has a desktop; see test_computer_use_live.py and test_e2b_desktop_live.py')
    with dg.session(ComputerUseEnvironment(task='t')) as session:
        with pytest.raises(DeepGymError, match='Daytona'):
            session.start()


def test_async_client(dg: DeepGym) -> None:
    env = load_environment('coin_change')
    reference = env.verifier_path.with_name('reference_solution.py').read_text()

    async def run() -> float:
        async with AsyncDeepGym(mode=dg.backend) as client:
            return (await client.run(env, reference)).score

    assert asyncio.run(run()) == 1.0
