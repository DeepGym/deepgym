"""Build Harbor images in E2B and reuse ready templates by content digest."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.sandboxes import open_now
from deepgym.sandboxes.availability import provider_api
from deepgym.sandboxes.build_log import FAILED, UNREAD, log_end, without_secrets
from deepgym.sandboxes.cli import context_digest
from deepgym.sandboxes.e2b.builds import (
    IDS,
    UNSTARTED_S,
    fail,
    failures,
    live,
    newest,
    read_again,
    refuse_failed,
    refuse_held_back,
    state,
    state_after,
)
from deepgym.sandboxes.e2b.image_env import NO_GREETING, record
from deepgym.sandboxes.image_steps import SEAL, SESSION_TOOLS, install_clis, refusal
from deepgym.sandboxes.places import E2B_BUILDS
from deepgym.sandboxes.protocol import Sandbox, SandboxResources
from deepgym.sandboxes.registry import (
    dockerfile_instructions,
    dockerfile_user,
    image_env,
    resolve_image,
)

if TYPE_CHECKING:
    from e2b import LogEntry, TemplateClass

logger = logging.getLogger(__name__)

# Change when the steps applied to the same image or build context change. The steps
# _ready_build adds are part of the key on their own.
_RECIPE_VERSION = 1
# What every task image gets last, in order, so sessions can start on it.
_SESSION_STEPS = (SESSION_TOOLS, SEAL)
_RESOURCE_LIMIT = re.compile(
    r"(?:CPU count|Memory) (?:can't be higher than|must be at most) \d+|plan limit is \d+ vCPU",
    re.I,
)
_FROM = re.compile(r'^[ \t]*FROM[ \t]+(?:--platform=linux/amd64[ \t]+)?(\S+)', re.I | re.M)
_WORKDIR = re.compile(r'^[ \t]*WORKDIR[ \t]', re.I | re.M)
_MISREAD = (
    'While E2B builds this Dockerfile, a variable in this line can have another value than with '
    'Docker, mostly an empty one. Where you can, write the value itself: %s'
)
_LOST_FOLDER = (
    'E2B does not keep the folder of the FROM image %s. This Dockerfile has no WORKDIR line, so '
    'its RUN and COPY lines start in /, and agent and tests in /home/user unless task.toml sets a '
    'workdir. To start in %s, as with Docker, add this line below FROM: WORKDIR %s'
)
_BUILDS_AGAIN = (
    "E2B failed the build of %s because it can't read a character that a step printed. Building "
    'the image once more: the steps that are done print nothing then.'
)


class _Recording(NamedTuple):
    """The lists a :func:`record_builds` block fills: templates built, then reused, then what
    E2B printed while it built them."""

    built: list[str]
    kept: list[str]
    logs: list[str]


_said: dict[tuple[str, ...], object] = {}
"""What :func:`_warn_once` has said."""
# What record_builds fills in this context, if anything.
_recording: ContextVar[_Recording | None] = ContextVar('_recording', default=None)


@cache
def _build_lock(name: str) -> threading.Lock:
    """Coalesce concurrent runs of one image without serializing unrelated builds."""
    return threading.Lock()


if hasattr(os, 'register_at_fork'):  # A child has none of the threads that hold one now.
    os.register_at_fork(after_in_child=_build_lock.cache_clear)


@contextmanager
def record_builds(built: list[str], kept: list[str], logs: list[str]) -> Iterator[None]:
    """In the block, in this thread, build each template that is needed under a name of its
    own, which no other run knows, and add the name to *built*, before the build so an
    interrupted one is known too; add each ready template reused to *kept*, as other runs may
    use it; add the lines E2B printed while building, without what looks like a secret, to *logs*,
    a failed build's too. A caller that must leave nothing behind deletes *built* with
    :func:`delete_template`."""
    token = _recording.set(_Recording(built, kept, logs))
    try:
        yield
    finally:
        _recording.reset(token)


def delete_template(name: str) -> None:
    """Delete the E2B template or snapshot *name*; one that is gone already is no error.

    Raises:
        Exception: The E2B SDK's error for a failure E2B reports, or its connection's.
    """
    from e2b import Sandbox as Client

    # E2B deletes a template and a snapshot alike, by name or id, with this one call in
    # every SDK release DeepGym supports.
    Client.delete_snapshot(name)


@provider_api('e2b')
def _build(template: TemplateClass, digest: str, resources: SandboxResources, image: str) -> str:
    """Build *template*, made of *image*, unless it is ready, and return its name.

    Of processes that need the same one at once, each uses the build that E2B goes on with, whoever
    asked for it (see :mod:`~deepgym.sandboxes.e2b.builds`), and builds once more itself if that
    one fails. So it does if E2B can't read what a step printed. Of runs in this process one builds,
    and another one if that fails. If that does too, all who waited for it fail.
    """
    cpus, memory = resources.cpus, resources.memory_mb
    if cpus is not None and cpus > 1:
        cpus += cpus % 2
    if memory is not None:
        memory += memory % 2
    digest = f'{_RECIPE_VERSION}\0{digest}\0{cpus}\0{memory}'
    key = base64.b32encode(hashlib.sha256(digest.encode()).digest()).decode().rstrip('=')
    name = 'deepgym-' + key.lower()
    recording = _recording.get()
    came, known = time.monotonic(), len(failures.get(digest, []))
    with _build_lock(name):
        open_now.check_not_interrupted()
        refuse_held_back(name)
        refuse_failed(digest, known)
        # Only a ready build can start a sandbox, even if the name exists.
        if (state_after(name)[0] if recording is None else state(live(name))) == 'ready':
            if recording is not None:
                recording.kept.append(name)
            return name
        if recording is not None:
            # Any run of the same image may use the shared name, so a build its caller
            # deletes gets a name of its own.
            name = f'deepgym-{uuid4().hex}'
            recording.built.append(name)
        size = SandboxResources(cpus, memory)
        for last in (False, True):
            build = partial(_build_now, template, name, size, resources, digest, image, last=last)
            ended = E2B_BUILDS.build(build, since=came)
            if ended is None:
                return name
            now, failure = state_after(name, UNSTARTED_S)
            if now == 'ready':
                return name
            came = time.monotonic()
        why = failure or ended
        said = f'ended for one of another process, that did not get ready either: {why}'
        error = SandboxError(f'{FAILED} {resources}: {said}{log_end((), digest, str(why))}')
        fail(digest, error, why)


@provider_api('e2b')
def _build_now(
    template: TemplateClass,
    name: str,
    size: SandboxResources,
    resources: SandboxResources,
    source: str,
    image: str,
    has_place: Callable[[], None],
    *,
    last: bool,
) -> Exception | None:
    """Have E2B build *template*, made of *image* from *source*, in the *size* it has for the
    *resources* asked for. Call *has_place* once E2B has a place for the build.

    Returns:
        None once it is built. Its error if E2B ended this build for one of another process or, but
        for the *last* build, if it can't read what a step printed: a step that is done isn't run
        again, so it prints nothing in the next one.

    Raises:
        SandboxUnreachableError: E2B's refusal, if the account is full.
    """
    from e2b import BuildException, SandboxException, Template

    recording = _recording.get()
    logs: list[str] = []

    def log(entry: LogEntry) -> None:
        logs.append(entry.message)
        if IDS.fullmatch(entry.message):
            has_place()

    before = newest(name)
    try:
        Template.build(
            template,
            name,
            cpu_count=size.cpus,
            memory_mb=size.memory_mb,
            on_build_logs=log,
        )
    except (BuildException, SandboxException) as exc:
        if getattr(exc, 'status_code', None) == 429:
            if not any(map(IDS.fullmatch, logs)):
                recording = None  # E2B refused the build, so it has no log.
            raise
        refuse_held_back(name, exc)
        others = ({newest(name)} - {None, before}) | live(name).keys()
        # The SDK logs the id of ours.
        if any(not any(other in line for line in logs) for other in others):
            return exc
        if exc.__cause__ is None:
            # The SDK raises its upload error while it handles the transport's (no
            # connection, a 503) without chaining it; chained, the reason it failed is
            # one is_infrastructure_failure can read.
            exc.__cause__ = exc.__context__
        unread = UNREAD in str(exc)
        if unread and (last or recording is not None):  # else nobody sees them
            logs[:] = read_again(logs)
        if reason := refusal(logs):
            fail(source, IncompatibleTaskError(reason), exc)
        if unread and not last:
            logger.warning(_BUILDS_AGAIN, image)
            return exc
        message = f'{FAILED} {resources}: {exc}'
        if _RESOURCE_LIMIT.search(str(exc)):
            fail(source, IncompatibleTaskError(message), exc)
        fail(source, SandboxError(message + log_end(logs, source, str(exc))), exc)
    finally:
        if recording is not None:
            recording.logs.extend(without_secrets(logs, source))
    return None


def _ready_build(
    template: TemplateClass, digest: str, resources: SandboxResources, image: str, keep_env: str
) -> str:
    """Build a task image with these steps last, as root: *keep_env*, its
    :func:`~deepgym.sandboxes.e2b.image_env.record`, and what sessions need (see
    :mod:`~deepgym.sandboxes.image_steps`). An image that those refuse is never allocated."""
    steps = (keep_env, *_SESSION_STEPS)
    for step in steps:
        template = template.run_cmd(step, user='root')
    return _build(template, '\0'.join((digest, *steps)), resources, image)


def _warn_once(message: str, *values: str) -> None:
    """Say it once in this process, however many runs build the same file at once."""
    mine = object()
    if _said.setdefault((message, *values), mine) is mine:  # atomic
        logger.warning(message, *values)


def image_template(
    image: str, resources: SandboxResources = SandboxResources()
) -> tuple[str, str | None]:
    """Build a registry image in E2B with the same default working directory."""
    from e2b import Template

    pinned, workdir, user = resolve_image(image)
    template = Template().from_image(pinned)
    if workdir:
        template.set_workdir(workdir)
    keep_env = record(image_env(image) or ())
    return _ready_build(template, pinned.split('@')[1], resources, image, keep_env), user


def build_context(
    context: Path, resources: SandboxResources = SandboxResources()
) -> tuple[str, str | None]:
    """Build a single-stage Dockerfile using only this task's validated context."""
    from e2b import Template

    from deepgym.sandboxes.e2b.dockerfile import written_out

    source = (context / 'Dockerfile').read_text(encoding='utf-8')
    headers = dockerfile_instructions(source)
    stages = list(_FROM.finditer(headers))
    if len(stages) != 1 or stages[0][1].startswith('--'):
        raise IncompatibleTaskError('E2B needs one Dockerfile FROM with a linux/amd64 image')
    stage = stages[0]
    pinned, folder, user = resolve_image(stage[1])
    user = dockerfile_user(headers, user)
    if folder not in (None, '/') and not _WORKDIR.search(headers):
        _warn_once(_LOST_FOLDER, stage[1], folder, folder)
    definition = source[: stage.start(1)] + pinned + source[stage.end(1) :]
    definition, env, build_args, misread = written_out(definition, image_env(stage[1]))
    for instruction in misread:
        _warn_once(_MISREAD, instruction)
    template = Template(file_context_path=context).from_dockerfile(definition)
    digest = f'{definition}\0{context_digest(context)}'
    keep_env = record(env, build_args, no_greeting=NO_GREETING in definition)
    return _ready_build(template, digest, resources, f'{context}/Dockerfile', keep_env), user


def check_allocation(box: Sandbox, requested: SandboxResources) -> None:
    """Refuse an undersized sandbox before setup or grading and release it on any error."""
    if requested == SandboxResources():
        return
    try:
        from e2b import Sandbox as Client

        with provider_api('e2b'):
            info = Client.get_info(box.id)
        if (requested.cpus is not None and info.cpu_count < requested.cpus) or (
            requested.memory_mb is not None and info.memory_mb < requested.memory_mb
        ):
            available = SandboxResources(info.cpu_count, info.memory_mb)
            raise IncompatibleTaskError(f'E2B requested {requested}, available {available}')
    except BaseException:
        box.delete()
        raise


@provider_api('e2b')
def cli_template(base: str, resources: SandboxResources = SandboxResources()) -> str:
    """Install the tested CLIs on a separate build of the task template."""
    from e2b import Template

    setup = install_clis()
    build = base  # Older SDKs always rebuild in _build.
    if hasattr(Template, 'get_info'):
        ready = Template.get_info(base).default_build
        if ready is None:
            raise SandboxError('The Harbor task template has no ready build')
        build = ready.build_id
    template = Template().from_template(base).run_cmd(setup, user='root')
    return _build(template, f'cli\0{build}\0{setup}', resources, f'{base} with the CLIs')
