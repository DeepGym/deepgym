"""What a run needs of the python3 in its image, which starts files of this library there.

An image can have an old Python, or a small one without all of the standard library. Once the
agent acts, a file that does not load there counts as a failure of the agent's. So the setup of
a sandbox refuses a Python that is older than the run needs, or that can't load a file which the
run starts later.

Only text is made here, for a shell in the sandbox.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepgym.harbor.task import HarborTask
    from deepgym.models import HarborConditions, MultiTurnEnvironment

HARBOR_PYTHON = (3, 7)
"""The oldest Python that a Harbor task runs on, as in Debian 10."""
GYM_PYTHON = (3, 8)
"""The oldest Python that verifiers and answers run on, as in Ubuntu 20.04."""
# What a verifier loads the answer with.
_RUNTIME = 'solution_runtime.py'
# What ends an agent before what it left is read or graded.
_STOP_AGENT = ('_pid_namespace.py', '_shared_memory.py')
# What runs a task's collect hooks.
_HOOKS = 'harbor/collect_runner.py'

_NEW_ENOUGH = """\
import sys
has, needs = sys.version_info[:3], {oldest}
if has < needs:
    sys.exit('the image has Python %d.%d.%d, and this run needs %d.%d or later' % (has + needs))
"""

# A name and a source each. One without a source has it on stdin, too long for a command line.
_LOAD = """\
import sys
for name, source in zip(sys.argv[1::2], sys.argv[2::2]):
    module = type(sys)(name)
    module.__file__ = name
    try:
        exec(compile(source or sys.stdin.read(), name, 'exec'), module.__dict__)
    except Exception as exc:
        sys.exit(f"it can't load {name}: {type(exc).__name__}: {exc}")
"""


def source_of(script: str) -> str:
    """The text of *script*, a path in this package."""
    return (Path(__file__).parent / script).read_text(encoding='utf-8')


def _standalone(helper: str, *args: str) -> str:
    """Invoke the library file *helper* (relative to this package; stdlib only) standalone
    with a trusted interpreter inside the sandbox. Isolated (``-I``), so neither the work
    directory it runs in nor any variable puts a module of the agent's ahead of the stdlib."""
    return shlex.join(['python3', '-I', '-S', '-c', source_of(helper), *args])


def new_enough(oldest: tuple[int, int]) -> str:
    """The command that fails if the image's python3 is older than *oldest*, and says so."""
    return shlex.join(['python3', '-I', '-S', '-c', _NEW_ENOUGH.format(oldest=oldest)])


@dataclass(frozen=True)
class ImagePython:
    """What a run needs of the python3 in its image."""

    oldest: tuple[int, int] = GYM_PYTHON
    scripts: tuple[str, ...] = ()
    """The files that it starts once the agent has acted, by their path in this package."""
    users: tuple[str, ...] = ('agent', 'verifier')
    """Who starts python3 beside root."""

    @classmethod
    def for_session(cls, env: MultiTurnEnvironment) -> ImagePython:
        """What a session of *env* needs."""
        if not env.step_verifier_code + env.final_verifier_code:
            return cls(HARBOR_PYTHON, users=())  # No score to protect: what the setup itself needs.
        scripts = ['_http_request.py'] if env.tools else []
        if env.stop_agent_before_grading:
            scripts += _STOP_AGENT
        if 'deepgym_solution' in env.step_verifier_code + env.final_verifier_code:
            scripts.append(_RUNTIME)
        return cls(scripts=tuple(scripts))

    @classmethod
    def for_harbor(
        cls, task: HarborTask, workdir: str, agents: HarborConditions | None = None
    ) -> ImagePython:
        """What *task* with the agent's *workdir* needs in its grader's sandbox, or in the agent's
        under the conditions *agents*."""
        # A machine that itself goes on into grading hands nothing over.
        outputs = task.sends_outputs(workdir) and not (agents and agents.snapshot_mode)
        # The grader alone starts the first, but mostly has the agent's image. So try it here too.
        scripts = [
            'harbor/handed_in.py',
            'harbor/artifacts.py' if outputs else 'harbor/workdir_links.py',
        ]
        if agents and task.collect_hooks:
            scripts.append(_HOOKS)
        stops = agents and (agents.snapshot_mode or task.collect_hooks)
        if stops and agents.agent_user.split(':')[0] not in ('root', '0'):
            scripts += _STOP_AGENT
        return cls(HARBOR_PYTHON, tuple(scripts), ('agent',) if outputs else ())

    def load(self, runtime: str | None) -> str:
        """The command that loads each of :attr:`scripts`, but runs none. *runtime* is where the
        sandbox has what a verifier loads the answer with, if it can have that."""
        # A small Python lacks what every verifier's frame imports.
        given = {"Python's json": 'import json'} if 'verifier' in self.users else {}
        if _HOOKS in self.scripts:
            given["Python's ctypes"] = 'import ctypes'  # It imports that only when it runs.
        given |= {f'deepgym/{name}': source_of(name) for name in self.scripts if name != _RUNTIME}
        stdin = ''
        if runtime and _RUNTIME in self.scripts:
            given[f'deepgym/{_RUNTIME}'] = ''
            stdin = f' < {shlex.quote(runtime)}'
        pairs = [part for pair in given.items() for part in pair]
        return shlex.join(['python3', '-I', '-S', '-c', _LOAD, *pairs]) + stdin

    def start(self, user: str) -> str:
        """The command that *user* is tried with: python3 if the run starts it as that user."""
        return 'python3 -I -S -c pass' if user in self.users else 'sh -c :'
