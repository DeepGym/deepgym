"""Live Windows desktop session on Daytona: a scripted agent (no model) opens Notepad, saves a
line and takes a screenshot, the verifier reads the file in the Linux grader sandbox, and both
sandboxes are gone afterwards.

Opt in with DEEPGYM_LIVE_PROVIDERS=daytona,windows: a Windows VM boots slower and costs more
than a Linux sandbox, so naming daytona alone doesn't start one. DEEPGYM_WINDOWS_SNAPSHOT
names the snapshot to boot, windows-large by default.
"""

import os
import time

from deepgym import Action, ComputerUseEnvironment, DeepGym
from tests.live_providers import needs_live

pytestmark = [*needs_live('daytona'), *needs_live('windows')]

NOTE = 'hello from deepgym'
VERIFIER = f"""import json, pathlib
note = pathlib.Path('note.txt').read_bytes().decode('utf-8-sig').strip()
ok = note == {NOTE!r}
print(json.dumps({{'score': float(ok), 'passed': ok, 'details': repr(note)}}))
"""
# Win+R, notepad, the line, Ctrl+S into the work directory, then a screenshot of the result.
STEPS = [
    Action(action_type='key', content='cmd+r'),
    Action(action_type='wait', amount=2),
    Action(action_type='type', content='notepad'),
    Action(action_type='key', content='enter'),
    Action(action_type='wait', amount=4),
    Action(action_type='type', content=NOTE),
    Action(action_type='key', content='ctrl+s'),
    Action(action_type='wait', amount=3),
    Action(action_type='type', content='C:\\deepgym\\note.txt'),
    Action(action_type='key', content='enter'),
    Action(action_type='wait', amount=2),
    Action(action_type='screenshot'),
    Action(action_type='done'),
]
# Tries the internet from the sandbox, as SYSTEM.
REACH = (
    'try { Invoke-WebRequest https://example.com -UseBasicParsing -TimeoutSec 10 | Out-Null; '
    "'online' } catch { 'offline' }"
)


def test_a_scripted_agent_saves_a_note_that_the_grader_reads() -> None:
    dg = DeepGym(mode='daytona')
    env = ComputerUseEnvironment(
        task='Save a line in Notepad as C:\\deepgym\\note.txt',
        os='windows',
        snapshot=os.environ.get('DEEPGYM_WINDOWS_SNAPSHOT', 'windows-large'),
        final_verifier_code=VERIFIER,
        timeout_per_step=120,
        setup_timeout=900,
    )
    started = time.monotonic()
    with dg.session(env) as session:
        box = session._backend._box
        session.start()
        network = box.exec(REACH, timeout=60).output
        observations = [session.step(action).observation for action in STEPS]
        result = session.score()
        grader = session._backend._graded.sandbox_id
    minutes = (time.monotonic() - started) / 60
    left = [
        sandbox.id
        for sandbox in dg._daytona.list()
        if 'deepgym_sandbox' in (sandbox.labels or {}) and sandbox.state != 'destroyed'
    ]
    print(
        f'sandbox {box.id}, class {box._sandbox.sandbox_class}, {env.snapshot}: {minutes:.1f} min'
    )
    print(f'deepgym_sandbox sandboxes left: {left}')

    assert all(observation.screenshot for observation in observations)
    assert 'offline' in network
    assert result.passed, result.output
    assert box.id not in left and grader not in left
