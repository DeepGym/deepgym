"""What the installed Codex asks its model for when it starts as DeepGym starts it in a sandbox.

The real CLI runs in all but the first test, so they are skipped where it is missing or of
another line than the tested release (``test_cli_compat.py`` says how to install that one). Its
model is a stand-in that answers with one message and asks for no tool, so no command runs. The
key is made up, and a request to any other host goes to a closed proxy.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

from deepgym import _cli_worker
from deepgym.agents.base import Budget
from deepgym.agents.cli import CodexAgent
from deepgym.agents.versions import SUPPORTED_CLIS
from deepgym.cli_codex_log import CODEX_LOG
from deepgym.cli_runtime import CliRequest, without_web_search
from tests.agents.test_cli import parser
from tests.codex_stand_in import Ran, run_codex

MODEL = 'gpt-6.3-astra'


def start(folder: Path, *, web_search: bool = False) -> Ran:
    """Run the CLI on one task in *folder*, with the command line of the adapter, the session's
    web search switch and the settings the supervisor adds."""
    release = SUPPORTED_CLIS['openai']
    codex = shutil.which(release.command)
    if codex is None:
        pytest.skip(f'{release.command} is not installed locally')
    env = {'PATH': os.environ['PATH'], 'HOME': str(folder), 'RUST_LOG': CODEX_LOG}
    banner = subprocess.run([codex, '--version'], env=env, capture_output=True, text=True)
    version = _cli_worker.parse_cli_version(banner.stdout)
    if not _cli_worker.cli_version_supported(version, release.version):
        pytest.skip(f'{release.command} {version} is not of the line of {release.version}')
    key = {'CODEX_API_KEY': 'made-up-key'}
    argv = CodexAgent(model=MODEL)._argv('task', Budget())
    request = CliRequest(argv=argv, env=key, provider='openai', timeout=None)
    argv = (request if web_search else without_web_search(request)).argv
    config = {'argv': [codex, *argv[1:]], 'prefix': [], 'cwd': folder, 'version_env': env}
    assert _cli_worker._codex_maximum(config) == 'max'
    options = config['argv'][: config['argv'].index('--')]
    return run_codex(options, folder, env | key, own_provider=True)


def test_the_command_line_holds_what_the_tests_below_show_of_the_installed_cli() -> None:
    argv = CodexAgent(model=MODEL)._argv('task', Budget())
    assert '--dangerously-bypass-approvals-and-sandbox' in argv
    assert {('--disable', 'statsig_gates'), ('--disable', 'plugins')} <= set(pairwise(argv))
    # Not shown below: a goal the model sets itself keeps a stored session going, never this one.
    assert '--ephemeral' in argv


def test_a_run_never_asks_to_approve_a_command(tmp_path: Path) -> None:
    """The CLI has the sandbox DeepGym runs it in, and nobody to ask: it tells its model that
    every command is let run, and names no one who would answer a request."""
    ran = start(tmp_path)
    told = json.dumps(ran.requests)
    assert 'Approval policy is currently never' in told
    assert '`sandbox_mode` is `danger-full-access`' in told
    assert 'approval' not in ran.done.stderr
    assert ran.asked == []


def test_a_run_asks_for_the_maximum_effort_and_reads_as_completed(tmp_path: Path) -> None:
    ran = start(tmp_path)
    (sent,) = ran.requests
    assert (sent['model'], sent['reasoning']['effort']) == (MODEL, 'max')
    events = parser('openai')
    for line in ran.done.stdout.splitlines():
        assert events.consume(json.loads(line)) is None
    assert events.finish(ran.done.returncode, None) == 'completed'
    assert (events.final_text, events.tracker.turns) == ('Done.', 1)
    assert (events.tracker.usage.input_tokens, events.tracker.usage.output_tokens) == (1, 1)


@pytest.mark.parametrize('web_search', [False, True])
def test_the_web_tool_is_offered_only_with_web_search(tmp_path: Path, web_search: bool) -> None:
    ran = start(tmp_path, web_search=web_search)
    assert ('web__run' in json.dumps(ran.requests)) is web_search


def test_a_run_uses_current_settings_and_asks_no_server_for_switches(tmp_path: Path) -> None:
    printed = start(tmp_path).done.stderr
    assert 'is deprecated' not in printed
    assert 'statsig' not in printed


def test_a_run_asks_no_other_host_for_plugins_or_anything_else(tmp_path: Path) -> None:
    """But the one that takes Codex's metrics, which it would ask for its switches too."""
    hosts = {line.split()[1] for line in start(tmp_path).refused}
    assert hosts <= {'ab.chatgpt.com:443'}
