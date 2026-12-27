"""What a Codex build's profile refuses fails: the real Codex with a build's arguments and
environment, and a stand-in model (test_builder_reads_cli.py says how). Skipped without Codex. Run
with Codex 0.177.4 and 0.180.0 on macOS and Debian 12.
"""

import json
from pathlib import Path

import pytest

from tests.codex_stand_in import run_codex
from tests.test_builder_reads_cli import _cli, _record, pytestmark, source

__all__ = ['pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
# Codex 0.180.0 chooses this by itself when it talks to OpenAI: a model decides, not a person.
_REVIEWED = ('-c', 'approvals_reviewer="auto_review"')


def _edit(path: Path) -> str:
    patch = f'*** Begin Patch\n*** Add File: {path}\n+made\n*** End Patch'
    return f'text(JSON.stringify(await tools.apply_patch({json.dumps(patch)})))'


def _run(command: str, **options: str) -> str:
    call = json.dumps({'cmd': command, **options})
    return f'text(JSON.stringify(await tools.exec_command({call})))'


@pytest.mark.parametrize(
    'rules',
    [
        pytest.param((), id='as a build starts it'),
        pytest.param(('-c', 'approval_policy="on-request"'), id='an organization forbids never'),
    ],
)
def test_what_the_profile_of_a_codex_build_refuses_fails_and_nobody_is_asked(
    rules: tuple[str, ...], source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _cli('codex')
    workspace, argv, env = _record('codex', source, tmp_path, monkeypatch)
    codex, command, *options = argv[: argv.index('--')]
    outside = tmp_path / 'outside'
    outside.mkdir()
    more = {'sandbox_permissions': 'require_escalated', 'justification': 'The build needs it.'}

    ran = run_codex(
        [codex, command, *_REVIEWED, *options, *rules],
        workspace,
        env,
        _edit(workspace / 'edit.txt'),
        _run('echo made > command.txt'),
        _edit(outside / 'edit.txt'),
        _run(f"echo made > '{outside}/command.txt'", **more),
    )

    made = [(workspace / name).read_text() for name in ('edit.txt', 'command.txt')]
    assert made == ['made\n', 'made\n']  # The agent works in its workspace as before.
    assert list(outside.iterdir()) == []
    assert ran.asked == []


def test_a_codex_build_offers_its_agent_no_web_search(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search runs at OpenAI, so the profile does not cover it. With the setting turned back the
    same request offers the tool."""
    _cli('codex')
    workspace, argv, env = _record('codex', source, tmp_path, monkeypatch)
    options = argv[: argv.index('--')]
    offered = [
        'web__run' in json.dumps(run_codex([*options, *more], workspace, env).requests)
        for more in ((), ('-c', 'web_search="live"'))
    ]
    assert offered == [False, True]
