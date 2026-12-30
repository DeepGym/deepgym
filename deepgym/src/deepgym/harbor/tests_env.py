"""The variables that tests/test.sh gets: all that the image sets, less BASH_ENV (see
:func:`~deepgym.sandboxes.image_variables.for_others`), what only the start files of a login shell
set, but for PATH and the locale, and what leads into a place that the agent could write.

Which places those are depends on the machine:

- On a fresh one, they are what the grader hands in: the declared outputs, or the whole work
  directory, and Harbor's folder for outputs. All else there is the image's own, whatever it has
  in the work directory included.
- On the agent's machine, resumed from a snapshot, they are what somebody besides root can change.
  After a root agent nothing else is left out, since no place there was out of its reach.

A list of paths loses only the entries that lead there. Any other value stays or goes whole, by the
paths that stand in it. One that starts with a dot and an empty entry are read in the work
directory. A list of folders that programs search, such as PATH, gets no relative entry at all,
since that would lead into each folder that the tests enter.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence

from deepgym.exceptions import SandboxError
from deepgym.harbor.handed_in import SAID
from deepgym.harbor.task import HarborTask
from deepgym.sandboxes import TRUSTED_PATH, closed_path
from deepgym.sandboxes.image_variables import Part, for_others, in_parts, is_path, paths_of, without
from deepgym.session import SandboxBackend, _standalone

_REMARK = (
    'The tests run without these variables of the image, as they can lead to where the agent '
    'could write: '
)
_SAID = re.compile(rf'^{SAID}(\[.*\])$', re.MULTILINE)
_FROM_START_FILES = frozenset({'PATH', 'LANG', 'LC_ALL', 'TERM'})
"""What the tests get of the start files of a login shell."""
_SEARCHED = frozenset(
    {
        *('PATH', 'LD_LIBRARY_PATH', 'PYTHONPATH', 'NODE_PATH', 'CLASSPATH', 'GEM_PATH'),
        *('LIBRARY_PATH', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'PKG_CONFIG_PATH'),
        *('PERL5LIB', 'RUBYLIB'),
    }
)
"""Where programs look for code. ``src`` is a folder there. Under another name, as in
``MODEL_PATH=bert-base``, a single word is a setting."""


def tests_env(
    backend: SandboxBackend, task: HarborTask, workdir: str, *, resumed: bool
) -> tuple[dict[str, str], str]:
    """The only variables tests/test.sh gets: the image's (see the module), HOME, and the task's
    ``[verifier].env``, which wins.

    Args:
        backend: The machine that the tests run on, before anything is handed in.
        task: The task that the tests are of.
        workdir: The agent's resolved work directory.
        resumed: Whether it is the agent's own machine.

    Returns:
        The variables, and a remark for the run on those that lost something. It is empty if none
        did or the task sets them itself.

    Raises:
        SandboxError: If the machine can't say where the paths lead.
    """
    image = _images(backend, resumed)
    parts = in_parts(for_others(image), backend.workdir)
    paths = paths_of(parts)
    within, above = _agents(backend, task, workdir, paths, resumed) if paths else (set(), set())

    def goes(name: str, part: Part) -> bool:
        out = within | above if name == 'PATH' else within
        return _loose(name, part) or not out.isdisjoint(part.paths)

    kept = without(parts, goes)
    less = [
        f'part of {name}' if name in kept else name
        for name, value in image.items()
        if kept.get(name) != value and name not in task.verifier_env
    ]
    remark = f'{_REMARK}{", ".join(less)}. [verifier.env] in task.toml can set them.'
    kept |= {'PATH': kept.get('PATH') or TRUSTED_PATH, 'HOME': '/root', **task.verifier_env}
    return kept, remark if less else ''


def _images(backend: SandboxBackend, resumed: bool) -> dict[str, str]:
    """What the image sets for the tests. Of what only the start files of a login shell set, that is
    :data:`_FROM_START_FILES`: with Docker the tests get none of it, so they may not work with the
    rest, such as a PYTHONPATH. On the agent's machine the folders that these files add to PATH come
    last, or the tests could find another program there than the usual one."""
    if (by_env := backend.set_by_env) is None:
        return backend.image_env
    given = by_env.keys() | _FROM_START_FILES
    image = {name: value for name, value in backend.image_env.items() if name in given}
    if resumed and 'PATH' in image:
        first = by_env.get('PATH', TRUSTED_PATH)
        folders = f'{first}:{TRUSTED_PATH}:{image["PATH"]}'.split(':')
        image['PATH'] = ':'.join(dict.fromkeys(folders))
    return image


def remarks_in(stderr: str) -> list[str]:
    """What a run was told of its image, out of what the run printed: which programs are closed to
    the agent, and the remark of :func:`tests_env`."""
    lines = stderr.splitlines()
    starts = closed_path.REMARK, _REMARK
    first = (next((line for line in lines if line.startswith(start)), '') for start in starts)
    return [line for line in first if line]


def _loose(name: str, part: Part) -> bool:
    """Whether *part* leads into each folder that the tests enter."""
    if part.text.startswith('/'):
        return False
    return name in _SEARCHED or name.endswith('PATH') and (part.listed or is_path(part.text))


def _agents(
    backend: SandboxBackend, task: HarborTask, workdir: str, paths: Sequence[str], resumed: bool
) -> tuple[set[str], set[str]]:
    """Those of *paths* that lead into a place the agent could write, and those that end in the
    folder right above one: on PATH, a program handed in there would have a name."""
    if resumed:
        roots = backend.only_roots(paths) if backend._agent_uid else paths
        return {*paths} - {*roots}, set()
    declared = task.resolved_artifacts(workdir)
    handed = [backend.workdir] if declared is None else [source for source, _ in declared]
    asked = backend.exec_trusted(
        _standalone('harbor/handed_in.py', backend.output_dir, *handed, '--', *paths), timeout=60
    )
    if not (said := _SAID.search(asked.output)):
        raise SandboxError(f"Could not look up the image's paths: {asked.output}")
    within, above = ast.literal_eval(said[1])
    return set(within), set(above)
