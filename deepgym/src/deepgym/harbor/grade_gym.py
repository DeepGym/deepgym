"""A DeepGym client that deletes every sandbox and template a patch grade started."""

from __future__ import annotations

import logging
import threading

from pydantic import BaseModel, ConfigDict

from deepgym.core import DeepGym
from deepgym.exceptions import DeepGymError
from deepgym.harbor.environment import HarborEnvironment
from deepgym.models import Environment
from deepgym.sandboxes import Provider, Sandbox

logger = logging.getLogger(__name__)

Phases = tuple[HarborEnvironment, HarborEnvironment, bool]
"""The agent's and the grader's environments, images resolved, and whether the grader
resumes the agent's snapshot (see :meth:`HarborEnvironment.phases`)."""


class Cleanup(BaseModel):
    """What :meth:`GradeGym.clean_up` deleted, by id, and what it could not."""

    model_config = ConfigDict(frozen=True)

    deleted_sandboxes: list[str]
    """The ids of the sandboxes the grade opened that are gone."""

    deleted_templates: list[str]
    """The templates built for the task under names of their own, then the snapshots runs
    took for their graders."""

    kept_templates: list[str]
    """The ready templates the grade reused: other runs may use them, so they stay."""

    not_deleted: list[str]
    """The sandboxes, then the templates and snapshots, that E2B did not delete."""


class GradeGym(DeepGym):
    """DeepGym that keeps every sandbox it opens, the templates :meth:`build` builds and the
    snapshots handed to :meth:`track_snapshot`, and deletes them all in :meth:`clean_up`; a
    ready template :meth:`build` reuses is kept.

    After :meth:`stop` it deletes its sandboxes at once and refuses to open more, so an
    interrupted grade ends without waiting for its runs.
    """

    def __init__(self, mode: Provider) -> None:
        super().__init__(mode=mode)
        self._built: list[str] = []
        self._kept: list[str] = []
        self._snapshots: list[str] = []
        self._sandboxes: list[Sandbox] = []
        self._stopped = False
        self._lock = threading.Lock()

    def build(self, env: HarborEnvironment) -> Phases:
        """Resolve *env*'s images as a run does. A ready template is reused and stays; the
        others are built under names of their own, which no other run uses, for
        :meth:`clean_up` to delete, even one whose build is interrupted (see
        :func:`~deepgym.sandboxes.e2b.images.record_builds`).

        Raises:
            DeepGymError: If the task can't run here or its image can't be built.
        """
        from deepgym.sandboxes.e2b.images import record_builds

        with record_builds(self._built, self._kept):
            return env.phases(self)

    def open_sandbox(self, env: Environment, *, internet: bool = False) -> Sandbox:
        """Open a sandbox as :meth:`DeepGym.open_sandbox` does and keep it for clean-up.

        Raises:
            DeepGymError: After :meth:`stop`; a sandbox that started meanwhile is deleted.
        """
        self._refuse_if_stopped()
        box = super().open_sandbox(env, internet=internet)
        with self._lock:
            self._sandboxes.append(box)
            stopped = self._stopped
        if stopped:  # stop() ran while this one started, so it did not delete it
            box.delete()
            self._refuse_if_stopped()
        return box

    def track_snapshot(self, name: str) -> None:
        """Delete the snapshot *name* in :meth:`clean_up` too, if its run did not."""
        with self._lock:
            self._snapshots.append(name)

    def stop(self) -> None:
        """Delete every sandbox now and refuse new ones."""
        with self._lock:
            self._stopped = True
            boxes = list(self._sandboxes)
        for box in boxes:
            box.delete()

    def clean_up(self) -> Cleanup:
        """Delete every sandbox, then every snapshot and built template, whether its run
        deleted it already or not: deleting one that is gone confirms it is gone. Call it
        once no run is left."""
        from deepgym.sandboxes.e2b.images import delete_template

        boxes, templates, left = [], [], []
        for box in self._sandboxes:
            (boxes if box.delete() else left).append(box.id)
        for name in [*self._built, *self._snapshots]:
            try:
                delete_template(name)
            except Exception as exc:  # E2B's own errors and its transport's
                logger.warning('Could not delete E2B template %s: %s', name, exc)
                left.append(name)
            else:
                templates.append(name)
        return Cleanup(
            deleted_sandboxes=boxes,
            deleted_templates=templates,
            kept_templates=list(self._kept),
            not_deleted=left,
        )

    def _refuse_if_stopped(self) -> None:
        if self._stopped:
            raise DeepGymError('The grade was interrupted, so no more sandboxes start')
