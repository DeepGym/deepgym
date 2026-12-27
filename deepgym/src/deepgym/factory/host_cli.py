"""Find this machine's agent CLI and its login, for a session that DeepGym starts."""

from __future__ import annotations

import shutil

from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.factory.builder_credentials import HostCredential, host_credential
from deepgym.factory.builder_path import cli_program
from deepgym.factory.builder_sandbox import AgentName
from deepgym.factory.builder_start import NotReadyError, check_claude, check_cli


def host_cli(agent: AgentName, source: str) -> tuple[str, HostCredential]:
    """The program of the CLI *agent*, and what it signs in to its model with. The program has
    started once, as a session that reads *source* starts it.

    Raises:
        NotReadyError: If the CLI is missing, signed out or too old, or does not start.
    """
    command = SUPPORTED_CLIS['anthropic' if agent == 'claude' else 'openai'].command
    found = shutil.which(command)
    if not found:
        raise NotReadyError(f'{command} is not on PATH. Install and sign in to the CLI first.')
    binary = cli_program(command, found)
    try:
        credential = host_credential(agent)
    except ValueError as exc:
        raise NotReadyError(str(exc)) from exc
    version = check_cli(agent, binary, source)
    if agent == 'claude':
        check_claude(version)
    return binary, credential
