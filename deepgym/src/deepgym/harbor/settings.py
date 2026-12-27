"""A Harbor task's networks and timeouts as DeepGym runs it, and where each comes from."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from deepgym.case_text import some, written_out
from deepgym.harbor.task import HarborTask, NetworkMode, _TaskToml, read_config
from deepgym.harbor.task_keys import unknown_keys

_AGENT_ONLINE_BY_DEFAULT = (
    'warning: the task sets no agent network, so on E2B and Modal outside strict mode the '
    "agent gets public internet, Harbor's default"
)
SERVICES_OUT_OF_REACH = (
    'warning: on E2B these tests run in a network of their own. Neither a service that the image '
    'starts, such as Postgres, nor a server that an agent with internet left running answers them '
    'there. If they need one, a right answer scores 0. The simplest way out is network_mode = '
    '"public" under [verifier] in task.toml, which gives the tests and the code they run internet. '
    'The others: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/'
    'importers.md#tests-that-need-a-service'
)
_LOCALHOST = re.compile(rb'localhost|127\.0\.0\.1')


class TaskSettings(BaseModel):
    """What a task gives its agent and its verifier, each marked set when its task.toml says
    so and default when Harbor's default applies, and the keys of it DeepGym ignores."""

    model_config = ConfigDict(frozen=True)

    agent_network: Literal['public', 'no-network']
    """The agent's network where it follows the task, on E2B and Modal outside strict mode.
    Elsewhere the agent is offline."""
    agent_network_set: bool
    """Whether ``[agent]`` or ``[environment]`` sets it; Harbor's default is public."""
    verifier_network: NetworkMode
    verifier_network_set: bool
    """Whether ``[verifier]``, ``[verifier.environment]`` or ``[environment]`` sets it;
    Harbor's default is public."""
    agent_timeout_sec: float | None
    """None when the task sets none: a script then gets 1800 s, and a CLI session no limit
    but its run's own."""
    verifier_timeout_sec: float
    verifier_timeout_set: bool
    """Whether ``[verifier]`` sets it; Harbor's default is 600 s."""
    unknown_keys: dict[str, str | None]
    """The keys Harbor doesn't know, each with the closest known key (see
    :func:`~deepgym.harbor.task_keys.unknown_keys`). DeepGym ignores them, as Harbor does."""
    services_out_of_reach: bool
    """Whether the tests name localhost and are :func:`tests_apart`."""

    @classmethod
    def from_task(cls, task: HarborTask) -> TaskSettings:
        """Read the settings of *task*, and its task.toml again for the keys it sets.

        Raises:
            OSError: If task.toml can no longer be read.
            ValueError: If it no longer parses.
        """
        written = read_config(task.path)
        config = _TaskToml.model_validate(written)
        return cls(
            agent_network='public' if task.agent_allow_internet else 'no-network',
            agent_network_set=(
                config.agent.network_mode is not None or config.environment.network is not None
            ),
            verifier_network=task.verifier_network,
            verifier_network_set=config.verifier_network is not None,
            agent_timeout_sec=task.agent_timeout_sec,
            verifier_timeout_sec=task.verifier_timeout_sec,
            verifier_timeout_set='timeout_sec' in config.verifier.model_fields_set,
            unknown_keys=unknown_keys(written),
            services_out_of_reach=tests_apart(task)
            and any(map(_LOCALHOST.search, task.tests.values())),
        )

    def lines(self) -> list[str]:
        """One line per phase, then a warning for each unknown key, one for an agent network
        the task leaves to Harbor's default and one for services out of the tests' reach."""
        agent_timeout = self.agent_timeout_sec
        return [
            f'agent: network={self.agent_network} ({_source(self.agent_network_set)}), '
            f'timeout={_seconds(agent_timeout)} ({_source(agent_timeout is not None)})',
            f'verifier: network={self.verifier_network} ({_source(self.verifier_network_set)}), '
            f'timeout={_seconds(self.verifier_timeout_sec)} '
            f'({_source(self.verifier_timeout_set)})',
            *(_ignored(key, close) for key, close in self.unknown_keys.items()),
            *([] if self.agent_network_set else [_AGENT_ONLINE_BY_DEFAULT]),
            *([SERVICES_OUT_OF_REACH] if self.services_out_of_reach else []),
        ]


def ignored_keys(folders: Mapping[str, Path]) -> list[str]:
    """A warning for each unknown key in the task.toml of *folders*, which are by name. Several get
    one together, as whole sets have the same one."""
    having: dict[str, list[str]] = {}
    for name, folder in folders.items():
        try:
            written = read_config(folder)
            _TaskToml.model_validate(written)
        except (OSError, ValueError):  # no such file, or it does not load: the command says that
            continue
        for key, close in unknown_keys(written).items():
            having.setdefault(_ignored(key, close), []).append(name)
    if len(folders) == 1:
        return list(having)
    return [f'{warning} ({some(names)})' for warning, names in having.items()]


def tests_apart(task: HarborTask) -> bool:
    """Whether E2B runs *task*'s tests in a network of their own, where a service that the
    image starts does not answer: offline tests on a copy of the agent's machine. A task with
    artifacts or a separate verifier environment gets a clean machine."""
    offline = task.verifier_network == 'no-network'
    return offline and task.shared_workdir and task.verifier_dockerfile is None


def _ignored(key: str, close: str | None) -> str:
    hint = f': did you mean {close}?' if close else ''
    return f'warning: ignored unknown key {written_out(key)}{hint}'


def _source(set_by_task: bool) -> str:
    return 'set' if set_by_task else 'default'


def _seconds(value: float | None) -> str:
    return 'none' if value is None else f'{value:g} s'
