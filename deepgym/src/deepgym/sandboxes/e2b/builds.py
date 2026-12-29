"""What E2B says of a template's builds. E2B ends a build when a newer one of the same template
begins, so of processes that need one at once, all but the newest wait for that one's build."""

from __future__ import annotations

import time

UNSTARTED_S = 300
"""How long another process may take to start a build that it asked for, which it does once E2B has
its files. After that the process counts as gone."""
_BUILD_S = 3600
"""How long another process's build may run. E2B itself ends one after an hour."""


def newest(name: str) -> str | None:
    """The id of the newest build of the template *name*. None if there is none, or if the SDK is
    older than 2.65 and can't tell."""
    from e2b import Template

    if not hasattr(Template, 'list_builds') or not Template.exists(name):
        return None
    builds = Template.list_builds(name, limit=1).next_items()
    return builds[0].build_id if builds else None


def state(name: str) -> str | None:
    """'ready' if a sandbox can start from the template *name*, else the state of its newest build.
    None as in :func:`newest`."""
    from e2b import Template

    if not hasattr(Template, 'get_info') or not Template.exists(name):
        return None
    info = Template.get_info(name)
    return 'ready' if info.default_build is not None else info.build_status


def state_after(name: str, unstarted_s: float = 0) -> str | None:
    """The :func:`state` of *name* once E2B no longer works on its newest build, or that took too
    long: an hour, or *unstarted_s* if its process has not started it."""
    begun = time.monotonic()
    while (now := state(name)) in ('building', 'waiting'):
        limit = _BUILD_S if now == 'building' else unstarted_s
        if time.monotonic() - begun >= limit:
            break
        time.sleep(1)
    return now
