"""Resolve a Harbor image and the account it declares before starting the agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepgym.exceptions import DeepGymError, IncompatibleTaskError
from deepgym.sandboxes import build_image
from deepgym.sandboxes.protocol import SandboxResources

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.harbor.environment import HarborEnvironment
    from deepgym.harbor.task import HarborTask


def prebuilt(dg: DeepGym, image: str, resources: SandboxResources) -> str:
    """Resolve a registry image for the grader. A bare E2B template is ready to boot."""
    if dg.backend == 'e2b' and ('/' in image or ':' in image):
        from deepgym.sandboxes.e2b.images import image_template

        return image_template(image, resources)[0]
    return image


def _build(dg: DeepGym, task: HarborTask) -> tuple[str, str | None]:
    if task.dockerfile is None:
        raise DeepGymError(
            f'{task.name} has neither [environment].docker_image nor environment/Dockerfile'
        )
    try:
        context = task.build_context
        if dg.backend == 'e2b':
            from deepgym.sandboxes.e2b.images import build_context

            return build_context(context, task.resources)
        return build_image(dg.backend, context, resources=task.resources), task.agent_user
    except ValueError as exc:
        raise DeepGymError(f'{task.name}: {exc}') from exc


def agent_image(env: HarborEnvironment, dg: DeepGym) -> HarborEnvironment:
    """Keep task overrides and already resolved images, including their user. A collect hook
    without a user gets the image's, as the agent does."""
    task = env.harbor_task
    image = env.image
    if not image:
        image, default_user = _build(dg, task)
    elif image != task.docker_image or dg.backend not in ('e2b', 'modal'):
        return env
    elif '/' not in image and ':' not in image:
        return env
    elif dg.backend == 'e2b':
        from deepgym.sandboxes.e2b.images import image_template

        image, default_user = image_template(image, task.resources)
    elif task.agent_user is not None and all(hook.user for hook in task.collect_hooks):
        return env
    else:
        from deepgym.sandboxes.registry import resolve_image

        image, _, default_user = resolve_image(image)
    if dg.backend in ('e2b', 'modal') and not dg.strict:
        if (user := default_user if task.agent_user is None else task.agent_user) is None:
            raise IncompatibleTaskError(
                'Unknown image USER. Set [agent].user or use strict=True on E2B'
            )
        hooks = tuple(
            hook.model_copy(update={'user': hook.user or default_user})
            for hook in task.collect_hooks
        )
        task = task.model_copy(update={'agent_user': user, 'collect_hooks': hooks})
    return env.model_copy(update={'image': image, 'harbor_task': task})


def verifier_image(agent: HarborEnvironment, dg: DeepGym) -> HarborEnvironment:
    """Choose the verifier sandbox before running the agent."""
    task = agent.harbor_task
    image = task.verifier_docker_image
    if image is None:
        if task.verifier_dockerfile is None:
            if 'Dockerfile' in task.tests and task.verifier_environment_mode != 'shared':
                raise DeepGymError(f'{agent.name}: the verifier tests/Dockerfile is unavailable')
            if dg.backend != 'e2b' or task.verifier_resources == task.resources:
                return agent
            # Same source, different allocation. The E2B build fixes its size.
            if task.docker_image:
                image = prebuilt(dg, task.docker_image, task.verifier_resources)
            else:
                image = build_image(
                    dg.backend, task.build_context, resources=task.verifier_resources
                )
            return agent.model_copy(update={'image': image, 'snapshot': None})
        try:
            image = build_image(
                dg.backend, task.verifier_build_context, resources=task.verifier_resources
            )
        except ValueError as exc:
            raise DeepGymError(f'{agent.name}: {exc}') from exc
    else:
        image = prebuilt(dg, image, task.verifier_resources)
    # Daytona gives a snapshot precedence over the image.
    return agent.model_copy(update={'image': image, 'snapshot': None})
