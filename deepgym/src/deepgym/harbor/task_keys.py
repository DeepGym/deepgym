"""The task.toml keys Harbor knows, to name the ones a task gets wrong and the ones that
DeepGym doesn't use.

Harbor loads a task.toml with pydantic models that keep their default for unknown keys,
which is to ignore them, and its linter reports each one as ``unknown-config-field`` with
the closest known key. DeepGym loads such a task the same way and names each unknown key in
the tables it reads. The keys are those of Harbor 0.29.0's
``src/harbor/models/task/config.py``, plus the older ``version``, ``memory`` and
``storage``, which Harbor still reads.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from typing import Any

_TOP = frozenset({
    'schema_version', 'version', 'task', 'metadata', 'verifier', 'agent', 'environment',
    'solution', 'source', 'multi_step_reward_strategy', 'steps', 'artifacts',
})  # fmt: skip
_ENVIRONMENT = frozenset({
    'network_mode', 'allowed_hosts', 'build_timeout_sec', 'docker_image', 'os', 'cpus',
    'memory_mb', 'storage_mb', 'gpus', 'gpu_types', 'tpu', 'mcp_servers', 'env', 'skills_dir',
    'healthcheck', 'workdir', 'allow_internet', 'memory', 'storage',
})  # fmt: skip
_AGENT = frozenset({'network_mode', 'allowed_hosts', 'timeout_sec', 'user'})
_VERIFIER = _AGENT | {'env', 'environment_mode', 'environment', 'collect'}
_ARTIFACT = frozenset({'source', 'destination', 'exclude', 'service'})
_COLLECT = frozenset({'command', 'service', 'timeout_sec', 'user'})

# What Harbor follows, DeepGym doesn't, and a score can depend on.
_UNUSED = (
    'environment.env', 'environment.healthcheck', 'environment.gpus', 'environment.tpu',
    'environment.mcp_servers', 'environment.skills_dir', 'environment.allowed_hosts',
    'agent.allowed_hosts', 'solution.env', 'verifier.user', 'verifier.allowed_hosts',
    'verifier.environment.env', 'verifier.environment.healthcheck',
    'verifier.environment.gpus', 'verifier.environment.tpu',
    'verifier.environment.allowed_hosts',
)  # fmt: skip
_NOTHING = (None, 0, '', [], {}, 'root')  # root: whom the tests run as anyway


def unknown_keys(config: Mapping[str, Any]) -> dict[str, str | None]:
    """Each key of a task.toml DeepGym loaded (*config*, as
    :func:`~deepgym.harbor.task.read_config` parses it) that Harbor doesn't know, in the
    tables DeepGym reads: the top level, ``[environment]``, ``[agent]``, ``[verifier]``,
    ``[verifier.environment]``, each artifact table and each collect hook.

    Returns:
        Each key by its path, such as ``agent.netwrok_mode``, mapped to the closest key its
        table has by difflib's measure (the one Harbor's linter suggests), or None when
        none is close.
    """
    verifier = config.get('verifier', {})
    tables = [
        ('', config, _TOP),
        ('environment.', config.get('environment', {}), _ENVIRONMENT),
        ('agent.', config.get('agent', {}), _AGENT),
        ('verifier.', verifier, _VERIFIER),
        ('verifier.environment.', verifier.get('environment', {}), _ENVIRONMENT),
        *(
            (f'artifacts[{index}].', entry, _ARTIFACT)
            for index, entry in enumerate(config.get('artifacts', ()))
            if isinstance(entry, dict)  # a path string is a whole entry
        ),
        *(
            (f'verifier.collect[{index}].', hook, _COLLECT)
            for index, hook in enumerate(verifier.get('collect', ()))
        ),
    ]
    return {
        prefix + key: next(iter(difflib.get_close_matches(key, sorted(known), n=1)), None)
        for prefix, table, known in tables
        for key in table
        if key not in known
    }


def unused_keys(config: Mapping[str, Any]) -> list[str]:
    """The keys of *config*, a task.toml as in :func:`unknown_keys`, that Harbor follows and
    DeepGym doesn't, each by its path, where they hold something that can change a score."""
    return [key for key in _UNUSED if _held(config, key) not in _NOTHING]


def _held(config: Mapping[str, Any], key: str) -> object:
    """What *config* holds at the path *key*; None if it isn't there."""
    held: Any = config
    for part in key.split('.'):
        held = held.get(part) if isinstance(held, dict) else None
    return held
