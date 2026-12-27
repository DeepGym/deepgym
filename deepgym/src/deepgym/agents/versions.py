"""Name the supported CLI releases in one place for adapters and image builders."""

import shlex
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict


class CliVersion(BaseModel):
    """Describe the tested release: the oldest supported, and the one image builders install.
    Later releases in its major version are accepted too."""

    model_config = ConfigDict(frozen=True)
    command: str
    package: str
    version: str


SUPPORTED_CLIS: Mapping[Literal['anthropic', 'openai'], CliVersion] = MappingProxyType(
    {
        'anthropic': CliVersion(
            command='claude', package='@anthropic-ai/claude-code', version='2.1.352'
        ),
        'openai': CliVersion(command='codex', package='@openai/codex', version='0.180.0'),
    }
)


def cli_install_command(*releases: CliVersion) -> str:
    """Return the npm installation command for the tested releases, for image builders.

    It installs under /usr/local, so the binaries land on the standard PATH the sandbox
    agent gets even when the image's Node comes from nvm or another custom prefix.

    Args:
        releases: The releases to install; both supported CLIs when none is given.

    Returns:
        A shell command that installs them; nothing is executed.
    """
    return shlex.join(
        [
            'npm',
            'install',
            '-g',
            '--prefix',
            '/usr/local',
            *(f'{cli.package}@{cli.version}' for cli in releases or SUPPORTED_CLIS.values()),
        ]
    )
