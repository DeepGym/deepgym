"""Running exported multi-turn tasks: DeepGym's Harbor runner, solution/solve.sh, and the
reward tests/test.sh writes."""

import io
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from deepgym.harbor import HarborEnvironment, export_environment
from deepgym.harbor.artifacts import install, pack, unpack
from deepgym.models import Action, MultiTurnEnvironment
from tests.harbor_folder_support import UNPACKS
from tests.test_harbor_export import run_exported_parser
from tests.test_harbor_export_multi_turn import _FAILS, _fix_amounts
from tests.test_harbor_isolation import _FakeClient, _inner


def _solve(folder: Path, workdir: Path) -> None:
    """Run the exported solution/solve.sh with *workdir* standing in for /app."""
    solve = folder / 'solution' / 'solve.sh'
    script = solve.read_text()
    assert 'cd /app ||' in script
    here = solve.with_name('solve_here.sh')  # beside steps/, which it finds from its own path
    here.write_text(script.replace('cd /app ||', f'cd {shlex.quote(str(workdir))} ||'))
    path = f'{Path(sys.executable).parent}{os.pathsep}{os.environ["PATH"]}'  # python3: this one
    done = subprocess.run(
        ['bash', str(here)], env={**os.environ, 'PATH': path}, stdin=subprocess.DEVNULL
    )
    assert done.returncode == 0


def test_exported_multi_turn_task_is_graded_in_its_own_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DeepGym's Harbor runner, on fake sandboxes: the agent works in the image built from
    environment/, the grader boots the one built from tests/, and what it installs there is
    the agent's /app."""
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    folder = export_environment(_fix_amounts(tmp_path), tmp_path)
    monkeypatch.setattr(
        'deepgym.harbor.images.build_image',
        lambda provider, context, *, resources: context.name,
    )
    client = _FakeClient()

    HarborEnvironment.from_dir(folder).run_with_deepgym(client, 'true')  # type: ignore[arg-type]

    assert client.images == ['environment', 'tests']
    restore = next(_inner(cmd) for cmd in client.boxes[1].commands if UNPACKS in cmd)
    assert f'install {shlex.quote(json.dumps([["/app", []]]))}' in restore


@pytest.mark.parametrize(('solved', 'reward'), [(False, 0.0), (True, 1.0)])
def test_exported_multi_turn_task_pays_the_reference_and_not_an_idle_agent(
    tmp_path: Path, solved: bool, reward: float
) -> None:
    """Graded as DeepGym's Harbor runner and tests/test.sh do, without a sandbox: a copy of
    environment/files stands in for /app, the runner's own transfer carries it to the
    verifier's folder (one path stands in for both sandboxes), the exported verifier runs
    there, and the exported reward parser reads what the verifier printed and exited with."""
    folder = export_environment(_fix_amounts(tmp_path), tmp_path)
    workdir, scratch = tmp_path.resolve() / 'app', tmp_path / 'scratch'
    shutil.copytree(folder / 'environment' / 'files', workdir)
    scratch.mkdir()
    if solved:
        _solve(folder, workdir)
    artifact, packed, stage = [(str(workdir), ())], io.BytesIO(), tmp_path / 'stage'
    pack(artifact, packed)
    shutil.rmtree(workdir)
    workdir.mkdir()  # the verifier's image: tests/Dockerfile leaves the folder empty
    stage.mkdir()
    unpack(artifact, io.BytesIO(packed.getvalue()), stage)
    install(artifact, stage)

    judged = subprocess.run(
        [sys.executable, str(folder / 'tests' / 'deepgym' / 'judge' / 'verifier.py')],
        cwd=workdir,
        env={'DEEPGYM_POLICY_DIR': str(workdir), 'TMPDIR': str(scratch)},
        capture_output=True,
        text=True,
    )
    code, logs = run_exported_parser(tmp_path / 'parser', judged.stdout, judged.returncode)

    assert code == 0, judged.stderr
    assert json.loads((logs / 'reward.json').read_text()) == {'reward': reward}
    # The verifier loaded amounts.py from the work directory and ran it, bug or fix.
    assert json.loads(judged.stdout.splitlines()[-1])['error_type'] is None
    # That parser is the single-turn task's, which this task's test.sh ends with too.
    single = (tmp_path / 'parser' / 'two_sum' / 'tests' / 'test.sh').read_text()
    assert (folder / 'tests' / 'test.sh').read_text().endswith(single[single.index('status=$?') :])


def test_exported_solve_script_replays_the_reference_as_a_session_applies_it(
    tmp_path: Path,
) -> None:
    written = "it's $HOME `id` \\n\n"
    env = MultiTurnEnvironment(
        name='steps',
        task='t',
        final_verifier_code=_FAILS,
        reference_actions=[
            Action(action_type='bash', content='exit 3'),  # the next action still runs
            Action(action_type='bash', content='mkdir made\necho here > made/by_bash.txt'),
            Action(action_type='code', content="open('code.txt', 'w').write(str(6 * 7))\n"),
            Action(action_type='write_file', path="deep/er/it's.txt", content=written),
            Action(action_type='done'),
            Action(action_type='write_file', path='late.txt', content='after done'),
        ],
    )
    folder = export_environment(env, tmp_path)
    workdir = tmp_path / 'app'
    workdir.mkdir()

    _solve(folder, workdir)

    files = {
        path.relative_to(workdir).as_posix(): path.read_text()
        for path in workdir.rglob('*')
        if path.is_file()
    }
    assert files == {
        'made/by_bash.txt': 'here\n',
        '_step.py': "open('code.txt', 'w').write(str(6 * 7))\n",
        'code.txt': '42',
        "deep/er/it's.txt": written,
    }
