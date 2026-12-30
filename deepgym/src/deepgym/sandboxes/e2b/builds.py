"""What E2B says of a template's builds. Of those that processes ask for at once, E2B goes on with
one, not always the newest, and ends the others. So a process whose build it ended waits for any."""

from __future__ import annotations

import time

UNSTARTED_S = 300
"""How long another process may take to start a build that it asked for, which it does once E2B has
its files. After that the process counts as gone."""
_BUILD_S = 3600
"""How long another process's build may run. E2B itself ends one after an hour."""
_LIVE = ['ready', 'building', 'waiting']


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


def state(name: str) -> str | None:
    """'ready' if a sandbox can start from the template *name*, else 'building' or 'waiting' if one
    of its builds is, else None."""
    states = live(name).values()
    return next((state for state in _LIVE if state in states), None)


def state_after(name: str, unstarted_s: float = 0) -> str | None:
    """The :func:`state` of *name* once none of its builds can still get ready, or that took too
    long: an hour, or *unstarted_s* if no process has started one."""
    begun = time.monotonic()
    while (now := state(name)) in ('building', 'waiting'):
        limit = _BUILD_S if now == 'building' else unstarted_s
        if time.monotonic() - begun >= limit:
            break
        time.sleep(1)
    return now
