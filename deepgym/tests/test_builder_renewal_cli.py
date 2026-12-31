"""The real Claude Code goes on with a headless build whose login was renewed. A stand-in model on
127.0.0.1 takes the first login for one command, and only the second one after it. Both are made
up, and no request leaves the machine (test_builder_reads_cli.py says how)."""

import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from deepgym.factory import builder_steps
from deepgym.factory.build_record import NoGymError
from deepgym.factory.build_store import load_builds, read_events
from deepgym.factory.builder import build
from deepgym.factory.builder_process import run_cli
from deepgym.factory.builder_session import is_refusal
from deepgym.factory.stand_in_model import _Model, served
from tests.test_builder_reads_cli import _PLATFORM, _cli, pytestmark, source

__all__ = ['pytestmark', 'source']  # Fixtures, bound here so pytest finds them.
_REVOKED = {
    'type': 'error',
    'error': {'type': 'permission_error', 'message': 'OAuth token has been revoked.'},
}


def test_the_session_goes_on_after_its_last_command(
    source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, builds_dir: Path
) -> None:
    _cli('claude')
    steps = tmp_path / 'out/steps'

    def login() -> str:
        return 'the-second-login' if steps.exists() else 'the-first-login'

    class Api(_Model):
        orders = [('Bash', {'command': f'echo {step} >> steps'}) for step in ('one', 'two')]

        def do_POST(self) -> None:  # noqa: N802
            if self.headers['authorization'] == f'Bearer {login()}':
                return super().do_POST()
            self.rfile.read(int(self.headers['content-length']))
            self.send('application/json', json.dumps(_REVOKED).encode(), 403)

    def run(
        argv: list[str], place: Path, env: dict[str, str], **options: object
    ) -> CompletedProcess[str]:
        # The keychain item named after the build's config folder, never the host's login.
        own = {'CLAUDE_SECURESTORAGE_CONFIG_DIR': env['CLAUDE_CONFIG_DIR']}
        return run_cli(argv, place, env | proxies | own, **options)

    monkeypatch.setattr('sys.platform', _PLATFORM)
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', tmp_path / 'console.db')
    stored = 'deepgym.cli_claude_login._stored_login'
    monkeypatch.setattr(stored, lambda config, environ: (login(), None))
    monkeypatch.setattr(builder_steps, 'run_cli', run)
    with served(Api) as (url, proxies, _):
        monkeypatch.setenv('ANTHROPIC_BASE_URL', url)
        with pytest.raises(NoGymError, match='left no gym'):
            build(str(source), 'claude', tmp_path / 'out', headless=True, mode='docker')

    assert steps.read_text() == 'one\ntwo\n'
    (record,) = load_builds(builds_dir)
    session = read_events(builds_dir, record.id)
    assert len({event['session_id'] for event in session if 'session_id' in event}) == 1
    assert [event['stdout'][:41] for event in session if 'stdout' in event] == [
        "Claude Code's login was renewed on this m"
    ]
    assert not [event for event in session if is_refusal(event)]
