"""The Harbor task files of a multi-turn environment, whose agent works in a folder.

The agent's image holds the environment's starting files and has run its setup. The
verifier's own image (tests/Dockerfile) starts with that folder empty, so what it grades is
what the agent left and nothing else. Root takes the folder over before the final verifier
reads it, and the reference actions become solution/solve.sh.
"""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import PurePosixPath

from deepgym.exceptions import DeepGymError
from deepgym.harbor.export_parts import (
    DOCKERFILE,
    WORKDIR,
    install_git,
    task_toml,
    verifier_folder,
)
from deepgym.judge import JudgeJob
from deepgym.models import Action, MultiTurnEnvironment, stays_inside
from deepgym.sandboxes.cli import DEFAULT_IMAGE
from deepgym.verifier_template import guard_crashes

# Where the image build keeps the environment's setup script while it runs.
_SETUP_SCRIPT = '/opt/deepgym-setup.sh'

# The verifier reads the agent's folder where it is, as root, so root makes the folder its
# own first. Every link that leads out of the folder goes (one to the judge's files would
# hand the verifier its own source as the agent's work). Then root owns every entry, none
# keeps a setuid, setgid or sticky bit and nobody else may write, however the runner
# handed the folder over: code the verifier starts as the solver can't put a link back, or
# become another user through a file the agent left.
#
# A folder this can't be done to is never graded as it stands. Where the agent made it so,
# that is the agent's 0, printed as a verifier prints its verdict, with the reason: an
# entry that can't be looked at (a folder that can't be listed, a path too long, folders nested
# too deep for Python 3.11 or older, too many links in a row for Python 3.12 or older; skipped,
# it could hide such a link), or a folder so large that the step outruns its time limit.
# Any other failure (a sandbox that refuses the chown, say) is not the agent's: the step
# exits nonzero with no verdict, and the run gets no reward.
_STAGE_WORKDIR = """\
/usr/bin/env -i PATH={path} python3 -I - {graded} {stage_limit} > {verdict} <<'EOF'
import json, os, signal, stat, subprocess, sys

def judged_zero(details):
    print(details, file=sys.stderr)
    verdict = {{'score': 0.0, 'passed': False, 'error_type': 'policy_sandbox_failure'}}
    print(json.dumps({{**verdict, 'details': details}}))
    sys.exit(1)

def stop(error):
    raise error

root, limit = os.path.realpath(sys.argv[1]), int(sys.argv[2])
late = f'{{root}} is too large to check in {{limit}}s'
signal.signal(signal.SIGALRM, lambda *_: judged_zero(late))
signal.alarm(limit)
try:
    links = [
        os.path.join(folder, name)
        for folder, folders, files in os.walk(root, onerror=stop)
        for name in folders + files
        if stat.S_ISLNK(os.lstat(os.path.join(folder, name)).st_mode)
    ]
    leaving = [p for p in links if os.path.commonpath((root, os.path.realpath(p))) != root]
except (OSError, RecursionError) as error:
    judged_zero(f'{{root}} has an entry that cannot be checked: {{error}}')
for path in leaving:
    os.unlink(path)
subprocess.run(['chown', '-hR', '0:0', root], check=True)
subprocess.run(['chmod', '-R', 'a-st,go-w', root], check=True)
EOF
status=$?"""

# tests/Dockerfile: the verifier's own image, the environment's base image with an empty
# work directory. In the agent's image, DeepGym's Harbor runner lays the agent's folder over
# the starting files there (see deepgym.harbor.artifacts.install), so a file the agent
# deleted would be graded as still present. Harbor uploads no tests to an image built from
# tests/, so the image holds them.
_VERIFIER_DOCKERFILE = """FROM {image}
RUN rm -rf {workdir} && mkdir -p {workdir}
COPY . /tests
"""


def multi_turn_files(env: MultiTurnEnvironment) -> dict[str, str | bytes]:
    """The task files of a multi-turn *env*, whose agent works in WORKDIR.

    Raises:
        DeepGymError: If a Harbor task can't carry *env* (see
            :func:`deepgym.harbor.export.export_environment`).
    """
    verifier = env.final_verifier_code
    refusals = [
        (env.desktop, 'needs a desktop, and a Harbor task gives its agent a shell only'),
        (
            env.tools,
            "declares API tools, which only DeepGym's tool runner, holding their credentials, "
            'can call',
        ),
        (
            env.root_service_start,
            'needs a service started as root at every boot (root_service_start), and a Harbor '
            'task has no boot step to run it',
        ),
        (
            env.step_verifier_code,
            'has a step verifier, and a Harbor task has one reward, from the final state',
        ),
        (env.volumes, 'mounts provider volumes, and a Harbor task carries only its image'),
        (not verifier, 'has no final verifier, so the task would have no reward'),
        (
            'DEEPGYM_AGENT_HOME' in verifier,
            "has a final verifier that reads the agent's home (DEEPGYM_AGENT_HOME), and only "
            'the work directory reaches a Harbor verifier',
        ),
        (
            'DEEPGYM_FINAL_REPLY' in verifier,
            "has a final verifier that reads the agent's final reply (DEEPGYM_FINAL_REPLY), "
            'and only the work directory reaches a Harbor verifier',
        ),
    ]
    for applies, reason in refusals:
        if applies:
            raise DeepGymError(f'{env.name} {reason}')
    # A session runs its final verifier as it is, but for the crash guard.
    job = JudgeJob(verifier=guard_crashes(verifier), solution='', timeout=env.timeout_per_step)
    actions = env.reference_actions
    solution = {} if actions is None else _replay_files(env.name, actions)
    setup = {'setup.sh': env.setup_script, 'setup.py': env.setup_code}
    git = install_git({'verifier.py': verifier, **setup, **solution})
    files = {
        'instruction.md': (
            f'{env.task.rstrip()}\n\nWork in `{WORKDIR}`: the files there when you stop are '
            'what is graded.\n'
        ),
        'task.toml': task_toml(env, WORKDIR, env.timeout_per_step),
        **_environment_files(env, git),
        **verifier_folder(job, WORKDIR, workdir=WORKDIR, stage=_STAGE_WORKDIR),
        'tests/Dockerfile': _VERIFIER_DOCKERFILE.format(
            image=env.image or DEFAULT_IMAGE, workdir=WORKDIR
        )
        + git,
        **solution,
    }
    return files


def _environment_files(env: MultiTurnEnvironment, git: str) -> dict[str, str | bytes]:
    """environment/: an image whose work directory is as a session's when the agent starts.

    The environment's files go in as the agent's and readable by everyone, as a session
    writes them, whatever umask made the build context: the user the verifier runs the
    agent's code as is not their owner. Then the setup script and the setup code run as the
    agent in the work directory, in a session's order (see
    :meth:`deepgym.session.Session.start`), and the image ends as root, the user a
    runner's own commands need. *git* is what :func:`install_git` gives, and goes before the
    setup, which may call it.

    Raises:
        DeepGymError: If a file's path is not a relative one inside the work directory.
    """
    files: dict[str, str | bytes] = {}
    steps: list[str] = []
    for rel, content in env.files.items():
        if not stays_inside(rel):
            raise DeepGymError(
                f'{env.name} has the starting file {rel!r}, which is not a relative path '
                'inside the work directory'
            )
        files[f'environment/files/{PurePosixPath(rel)}'] = content
    if files:
        steps += [
            f'COPY --chown=agent:agent files/ {WORKDIR}/',
            f'RUN chmod -R u=rwX,go=rX {WORKDIR}',
        ]
    if env.setup_script:
        files['environment/setup.sh'] = env.setup_script
        steps += [
            f'COPY --chown=agent:agent setup.sh {_SETUP_SCRIPT}',
            'USER agent',
            f'RUN bash {_SETUP_SCRIPT}',
            'USER root',
            f'RUN rm {_SETUP_SCRIPT}',
        ]
    if env.setup_code:  # a session leaves _setup.py in the work directory too
        files['environment/setup.py'] = env.setup_code
        steps += [
            f'COPY --chown=agent:agent setup.py {WORKDIR}/_setup.py',
            'USER agent',
            'RUN chmod 644 _setup.py && python3 _setup.py',
            'USER root',
        ]
    dockerfile = DOCKERFILE.format(image=env.image or DEFAULT_IMAGE, workdir=WORKDIR) + git
    files['environment/Dockerfile'] = dockerfile + ''.join(f'{step}\n' for step in steps)
    return files


def _replay_files(name: str, actions: Sequence[Action]) -> dict[str, str]:
    """solution/: solve.sh, which replays the reference *actions* of environment *name* in
    the work directory as a session applies them, and each action's content, byte for byte,
    in a file of its own under steps/.

    Every action runs whatever the one before it exited with, and ``done`` ends the replay,
    as it ends an episode.

    Raises:
        DeepGymError: If an action is not one a script can replay (anything but code, bash,
            write_file and done).
    """
    files: dict[str, str] = {}
    lines = [
        '#!/bin/bash',
        "# Generated by DeepGym: replay the environment's reference actions.",
        'steps="$(cd "$(dirname "$0")" && pwd)/steps"',
        f'cd {shlex.quote(WORKDIR)} || exit 1',
    ]
    for number, action in enumerate(actions, 1):
        step = f'"$steps/{number}"'
        match action.action_type:
            case 'done':
                break
            case 'bash':
                lines.append(f'bash {step}')
            case 'code':
                lines.append(f'cat {step} > _step.py && python3 _step.py')
            case 'write_file':
                target = PurePosixPath(str(action.path))
                lines.append(
                    f'mkdir -p -- {shlex.quote(str(target.parent))} && '
                    f'cat {step} > {shlex.quote(str(target))}'
                )
            case kind:
                raise DeepGymError(
                    f"{name}'s reference has a {kind} action, which a solve script can't replay"
                )
        files[f'solution/steps/{number}'] = action.content
    files['solution/solve.sh'] = '\n'.join([*lines, 'exit 0', ''])
    return files
