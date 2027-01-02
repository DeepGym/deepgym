"""What E2B says of a template's builds. Of those that processes ask for at once, E2B goes on with
one, not always the newest, and ends the others. So a process whose build it ended waits for any."""

from __future__ import annotations

import re
import time
from typing import NoReturn

from deepgym.exceptions import IncompatibleTaskError, is_infrastructure_failure
from deepgym.sandboxes.availability import UPDATE_E2B

UNSTARTED_S = 300
"""How long another process may take to start a build that it asked for, which it does once E2B has
its files. After that the process counts as gone."""
_BUILD_S = 3600
"""How long another process's build may run. E2B itself ends one after an hour."""
_LIVE = ['ready', 'building', 'waiting']
# E2B's own setup says so at its end. A RUN line that fails like this is the Dockerfile's fault.
_HELD_BACK = re.compile(r'provisioning.*\nE: Held packages were changed', re.S)
_ENDED_FOR_ANOTHER = re.compile(
    'superseded by a newer one|not in waiting state|no longer pending'
    "|Alias '.+' already used|inserting alias .+ duplicate key"
)
"""E2B's answers if processes ask for a build of one template at the same moment."""
IDS = re.compile(r'Template created with ID: (\S+), Build ID: (\S+)')
"""What the SDK logs of the build that it asks for, once E2B has a place for it."""
_held_back: set[str] = set()
"""The templates of which a build of this process ended so. Any other build would, too."""
failures: dict[str, list[Exception]] = {}
"""How the builds from a source failed in this process, the last one last."""


def fail(source: str, error: Exception, why: Exception) -> NoReturn:
    """Raise *error*, in which a build from *source* ended because of *why*. Note it in
    :data:`failures`, unless E2B or the network failed."""
    if not is_infrastructure_failure(why):
        noted = type(error)(str(error))  # without the stack, which holds the whole run
        failures.setdefault(source, []).append(noted)
    raise error from why


def refuse_failed(source: str, known: int) -> None:
    """Refuse a run that waited while two builds from *source* failed. After the first one of them
    builds again, since a step can fail by chance, but not if the image can't run on E2B at all.
    *known* is how many builds had failed when the run came.

    Raises:
        DeepGymError: How the last one failed.
    """
    new = failures.get(source, [])[known:]
    if len(new) > 1 or (new and isinstance(new[0], IncompatibleTaskError)):
        raise type(new[-1])(str(new[-1]))


def refuse_held_back(name: str, failure: Exception | None = None) -> None:
    """Refuse the template *name* if its image holds back a package that E2B has to update, by the
    *failure* of a build now or of one before.

    Raises:
        IncompatibleTaskError: That it is so, and what to do.
    """
    if _HELD_BACK.search(str(failure)):
        _held_back.add(name)
    if name in _held_back:
        raise IncompatibleTaskError(
            "E2B can't build this image: E2B's own setup has to update a package that the image "
            'holds back (apt-mark showhold lists those). That setup runs before every line of the '
            "Dockerfile, so a RUN line can't release the package. Use a base image in which it is "
            "released with apt-mark unhold, or, for a task that needs no network, mode='docker'"
        ) from failure


def newest(name: str) -> str | None:
    """The id of the newest build of the template *name*. None if there is none, or if the SDK is
    older than 2.65 and can't tell."""
    from e2b import Template

    if not hasattr(Template, 'list_builds') or not Template.exists(name):
        return None
    builds = Template.list_builds(name, limit=1).next_items()
    return builds[0].build_id if builds else None


def live(name: str) -> dict[str, str]:
    """The state of each build of the template *name* that is ready or can still get so, by its id.
    None of them if the SDK is older than 2.65 and can't tell."""
    from e2b import Template

    if not hasattr(Template, 'list_builds') or not Template.exists(name):
        return {}
    builds = Template.list_builds(name, statuses=_LIVE).next_items()
    return {build.build_id: build.status for build in builds}


def not_shared(failure: Exception) -> str:
    """The line to put below the *failure* of a build that E2B most likely ended for one of another
    process, if the SDK is older than 2.65, so that DeepGym can't wait for that one. Else empty.
    Such an SDK also asks again for a start whose answer got lost, which E2B can answer alike."""
    from e2b import Template

    if hasattr(Template, 'list_builds') or not _ENDED_FOR_ANOTHER.search(str(failure)):
        return ''
    return (
        '\nMost likely another process started a run on this image at the same moment. With Python '
        f'3.11 or newer, update the e2b package: {UPDATE_E2B}. With Python 3.10, start such runs '
        'one after the other, or all of them in one process.'
    )


def read_again(logs: list[str]) -> list[str]:
    """*logs*, which the SDK read of a build that failed, with all that E2B has of it. Once a step
    printed what E2B can't read, the SDK misses some lines and gets others twice. As they are if E2B
    doesn't give them again."""
    from e2b import BuildInfo, Template

    ids = next(filter(None, map(IDS.fullmatch, logs)), None)
    if ids is None:
        return logs
    build = BuildInfo(*ids.groups(), '', '')
    whole: list[str] = []
    try:
        # The SDK read as many as there were. What comes after them is of steps that go on.
        while len(whole) < len(logs) and (
            page := Template.get_build_status(build, logs_offset=len(whole)).log_entries
        ):
            whole += [entry.message for entry in page]
    except Exception:  # why the build failed counts, not this
        return logs
    return [*logs[: logs.index(ids[0]) + 1], *whole]


def state(builds: dict[str, str]) -> str | None:
    """'ready' if a sandbox can start from one of these :func:`live` *builds*, else 'building' or
    'waiting' if one of them is, else None."""
    return next((state for state in _LIVE if state in builds.values()), None)


def _failure(name: str, build: str) -> Exception | None:
    """What the process gets that asked for this *build* of the template *name*, which failed. None
    if the template was deleted."""
    from e2b import BuildException, BuildInfo, Template

    if not Template.exists(name):
        return None
    template = Template.get_info(name).template_id
    reason = Template.get_build_status(BuildInfo(template, build, name, name)).reason
    return BuildException(reason.message if reason else 'Build failed')


def state_after(name: str, unstarted_s: float = 0) -> tuple[str | None, Exception | None]:
    """The :func:`state` of *name* once none of its builds can still get ready, or that took too
    long: an hour, or *unstarted_s* if no process has started one. Then what the last of them that
    ran meanwhile failed with, if it did.

    Raises:
        IncompatibleTaskError: It failed as :func:`refuse_held_back` says.
    """
    begun = time.monotonic()
    ran = None
    while (now := state(builds := live(name))) in ('building', 'waiting'):
        limit = _BUILD_S if now == 'building' else unstarted_s
        if time.monotonic() - begun >= limit:
            return now, None
        ran = next((build for build, said in builds.items() if said == 'building'), ran)
        time.sleep(1)
    failure = _failure(name, ran) if ran and now is None else None
    refuse_held_back(name, failure)
    return now, failure
