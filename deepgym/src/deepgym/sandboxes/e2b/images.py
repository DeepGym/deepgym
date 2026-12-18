"""Build Harbor images in E2B and reuse ready templates by content digest."""

from __future__ import annotations

import base64
import hashlib
import re
import threading
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.exceptions import IncompatibleTaskError, SandboxError
from deepgym.sandboxes.cli import context_digest
from deepgym.sandboxes.image_steps import NODE, SEAL, SESSION_TOOLS, refusal
from deepgym.sandboxes.protocol import Sandbox, SandboxResources
from deepgym.sandboxes.registry import dockerfile_instructions, dockerfile_user, resolve_image

if TYPE_CHECKING:
    from e2b import TemplateClass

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


@cache
def _build_lock(name: str) -> threading.Lock:
    """Coalesce concurrent runs of one image without serializing unrelated builds."""
    return threading.Lock()


def _build(
    template: TemplateClass, digest: str, resources: SandboxResources = SandboxResources()
) -> str:
    """Only a ready default build can start a sandbox, even if the tag exists."""
    from e2b import BuildException, SandboxException, Template

    cpus, memory = resources.cpus, resources.memory_mb
    if cpus is not None and cpus > 1:
        cpus += cpus % 2
    if memory is not None:
        memory += memory % 2
    digest = f'{_RECIPE_VERSION}\0{digest}\0{cpus}\0{memory}'
    key = base64.b32encode(hashlib.sha256(digest.encode()).digest()).decode().rstrip('=')
    name = 'deepgym-' + key.lower()
    with _build_lock(name):
        # Older SDKs cannot attest readiness. Rebuild instead of trusting their tags.
        if hasattr(Template, 'get_info') and Template.exists(name):
            if Template.get_info(name).default_build is not None:
                return name
        logs: list[str] = []
        try:
            Template.build(
                template,
                name,
                cpu_count=cpus,
                memory_mb=memory,
                on_build_logs=lambda entry: logs.append(entry.message),
            )
        except (BuildException, SandboxException) as exc:
            if reason := refusal(logs):
                raise IncompatibleTaskError(reason) from exc
            message = f'E2B build requested {resources}: {exc}'
            if _RESOURCE_LIMIT.search(str(exc)):
                raise IncompatibleTaskError(message) from exc
            raise SandboxError(message) from exc
    return name


def _ready_build(template: TemplateClass, digest: str, resources: SandboxResources) -> str:
    """Build a task image with the steps sessions need added last, as root (see
    :mod:`~deepgym.sandboxes.image_steps`); an image they refuse is never allocated."""
    for step in _SESSION_STEPS:
        template = template.run_cmd(step, user='root')
    return _build(template, '\0'.join((digest, *_SESSION_STEPS)), resources)


def image_template(
    image: str, resources: SandboxResources = SandboxResources()
) -> tuple[str, str | None]:
    """Build a registry image in E2B with the same default working directory."""
    from e2b import Template

    pinned, workdir, user = resolve_image(image)
    template = Template().from_image(pinned)
    if workdir:
        template.set_workdir(workdir)
    return _ready_build(template, pinned.split('@')[1], resources), user


def build_context(
    context: Path, resources: SandboxResources = SandboxResources()
) -> tuple[str, str | None]:
    """Build a single-stage Dockerfile using only this task's validated context."""
    from e2b import Template

    source = (context / 'Dockerfile').read_text(encoding='utf-8')
    headers = dockerfile_instructions(source)
    stages = list(_FROM.finditer(headers))
    if len(stages) != 1 or stages[0][1].startswith('--'):
        raise IncompatibleTaskError('E2B needs one Dockerfile FROM with a linux/amd64 image')
    stage = stages[0]
    pinned, _, user = resolve_image(stage[1])
    user = dockerfile_user(headers, user)
    definition = source[: stage.start(1)] + pinned + source[stage.end(1) :]
    template = Template(file_context_path=context).from_dockerfile(definition)
    return _ready_build(template, f'{pinned}\0{context_digest(context)}', resources), user


def check_allocation(box: Sandbox, requested: SandboxResources) -> None:
    """Refuse an undersized sandbox before setup or grading and release it on any error."""
    if requested == SandboxResources():
        return
    try:
        from e2b import Sandbox as Client

        info = Client.get_info(box.id)
        if (requested.cpus is not None and info.cpu_count < requested.cpus) or (
            requested.memory_mb is not None and info.memory_mb < requested.memory_mb
        ):
            available = SandboxResources(info.cpu_count, info.memory_mb)
            raise IncompatibleTaskError(f'E2B requested {requested}, available {available}')
    except BaseException:
        box.delete()
        raise


def cli_template(base: str, resources: SandboxResources = SandboxResources()) -> str:
    """Install the tested CLIs on a separate build of the task template."""
    from e2b import Template

    from deepgym.agents.versions import cli_install_command

    setup = f'{NODE}\n{cli_install_command()}\nclaude --version && codex --version'
    build = base  # Older SDKs always rebuild in _build.
    if hasattr(Template, 'get_info'):
        ready = Template.get_info(base).default_build
        if ready is None:
            raise SandboxError('The Harbor task template has no ready build')
        build = ready.build_id
    template = Template().from_template(base).run_cmd(setup, user='root')
    return _build(template, f'cli\0{build}\0{setup}', resources)
