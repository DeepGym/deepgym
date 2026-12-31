"""Check the authoring child's environment and the trace the console actually stores."""

import base64
import os
import sys
from pathlib import Path

import pytest

from deepgym.console.episode_store import read_held_traces
from deepgym.factory.builder import build
from deepgym.factory.builder_credentials import host_credential, trace_scrubber
from deepgym.factory.builder_sandbox import AgentName

# The host's own CLI homes are the test's: a build reads its login there and must not write.
pytestmark = pytest.mark.usefixtures('bare_host')

_SOURCE = 'https://example.org/project?download=query%2Bsecret#access_token=fragment%2Bsecret'
# Fake values only. The CLI prints each as a .env or credential file would show it.
_DOTENV = {
    'GITHUB_TOKEN': 'ghp_' + 'Fake0Token1' * 4,
    'E2B_API_KEY': 'e2b_' + 'f4ke' * 10,
    'aws_secret_access_key': 'fAkE/Secret+Value/0123456789abcdefGHIJ',
    'SERVICE_URL_ID': 'Xk29fJ2LqP0aZ8mN4bV7cD1e',
    'SMTP_PASS': 'hunter2hunter2hunter2',
}


@pytest.mark.parametrize(
    ('agent', 'selected'),
    [
        ('claude', 'ANTHROPIC_API_KEY'),
        ('claude', 'ANTHROPIC_AUTH_TOKEN'),
        ('claude', 'CLAUDE_CODE_OAUTH_TOKEN'),
        ('codex', 'CODEX_API_KEY'),
        ('codex', 'OPENAI_API_KEY'),
    ],
)
def test_private_authoring_inputs(
    agent: AgentName, selected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Echo credentials in many forms from a failing fake CLI and inspect the stored episode."""
    claude = ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN')
    keys = {*claude, 'CODEX_API_KEY', 'OPENAI_API_KEY'}
    # One Claude Code credential, the selected one if it is Claude Code's, and both Codex keys.
    for key in (selected if selected in claude else claude[0], 'CODEX_API_KEY', 'OPENAI_API_KEY'):
        monkeypatch.setenv(key, f'private-{key}')
    if selected == 'OPENAI_API_KEY':
        monkeypatch.delenv('CODEX_API_KEY')
    monkeypatch.setenv('GITHUB_TOKEN', 'unrelated-private-value')
    monkeypatch.setenv('CLAUDE_CODE_SUBPROCESS_ENV_SCRUB', '1')  # The host's own.
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'parent-qa'))
    db = tmp_path / 'console.db'
    child_key = selected if agent == 'claude' else 'CODEX_API_KEY'
    isolation = (
        # It conflicts with the build's sandbox settings on Linux.
        'assert "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB" not in os.environ\n'
        'assert os.environ["GIT_CONFIG_GLOBAL"] == os.devnull\n'
        'assert os.environ["GIT_CONFIG_NOSYSTEM"] == os.environ["GIT_NO_LAZY_FETCH"] == "1"\n'
        if agent == 'claude'
        else 'assert Path(os.environ["TMPDIR"]) == Path.cwd() / ".tmp"\n'
        'assert Path(os.environ["TMPDIR"]).is_dir()\n'
    )
    monkeypatch.setattr('deepgym.console.episode_store.DEFAULT_DB_PATH', db)
    fake = tmp_path / agent
    fake.write_text(
        f'#!{sys.executable}\n'
        'import base64, json, os, sys\n'
        'from pathlib import Path\n'
        'from urllib.parse import quote\n'
        f'assert {keys!r}.intersection(os.environ) == {{{child_key!r}}}\n'
        'assert "GITHUB_TOKEN" not in os.environ\n'
        'assert Path(os.environ["DEEPGYM_QA_DIR"]) == Path.cwd() / "qa"\n'
        'assert os.environ["GIT_CEILING_DIRECTORIES"] == str(Path.cwd().parent)\n'
        f'{isolation}'
        f'assert {_SOURCE!r} in sys.argv[-1]\n'
        f'key = os.environ[{child_key!r}]\n'
        'print(json.dumps({key: [sys.argv[-1], "query+secret"]}))\n'
        'print("fragment+secret query%2Bsecret")\n'
        'print(json.dumps({"basic": base64.b64encode(("user:" + key).encode()).decode(),\n'
        '                  "hex": key.encode().hex().upper(), "url": quote(key, safe="")}))\n'
        'print(json.dumps({"wrapped": key[:9] + "\\n  " + key[9:], "parts": [key[:5], key[5:]]}))\n'
        'print("".join("%%%02x" % b for b in key.encode()))\n'
        f'env = {_DOTENV!r}\n'
        'lines = [f"{n:6}\\u2192{name}={value}" for n, (name, value) in enumerate(env.items())]\n'
        'print(json.dumps({"type": "user", "content": "\\n".join(lines)}))\n'
        'print(json.dumps({"text": "later: " + " ".join(env.values())}))\n'
        'print(key[:9]); print(key[9:])\n'
        'sys.exit(17)\n'
    )
    fake.chmod(0o755)
    if os.name == 'nt':
        fake.with_suffix('.cmd').write_text(f'@"{sys.executable}" "{fake}" %*\n')
    monkeypatch.setenv('PATH', os.pathsep.join([str(tmp_path), os.environ['PATH']]))

    with pytest.raises(ValueError, match=f'{agent} exited with code 17'):
        build(_SOURCE, agent, tmp_path / 'build', headless=True, mode='docker')

    (trace,) = read_held_traces(db).traces
    stored = trace.model_dump_json()
    key = f'private-{selected}'
    for secret in (
        key,
        key.encode().hex().upper(),
        base64.b64encode(f'user:{key}'.encode()).decode()[8:-4],
        key[5:],
        'query%2Bsecret',
        'query+secret',
        'fragment%2Bsecret',
        'fragment+secret',
        *_DOTENV.values(),
    ):
        assert secret not in stored
    assert trace.initial_observation.metadata['source'] == 'https://example.org/project'
    events = trace.steps[0].action.events
    assert '[REDACTED]' in events[0]
    assert events[1] == {'stdout': '[REDACTED] [REDACTED]'}
    assert events[2]['hex'] == events[2]['url'] == '[REDACTED]' in events[2]['basic']
    assert events[3] == {'wrapped': '[REDACTED]', 'parts': ['[REDACTED]', '[REDACTED]']}
    assert events[4] == {'stdout': '[REDACTED]'}
    assert 'aws_secret_access_key=[REDACTED]' in events[5]['content']
    assert events[6]['text'] == 'later: ' + ' '.join(['[REDACTED]'] * len(_DOTENV))
    assert list(events[7:]) == [{'stdout': '[REDACTED]'}] * 2


def test_the_trace_hides_the_custom_headers_a_build_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """They can hold a gateway's token, so the trace hides them as it hides a key, and each
    header's value alone, as a command may print it, unless it is too short to be one."""
    token = 'gw-' + 'Fake0Gateway1' * 3
    # Plain words, hidden only as a credential, a token the trace finds only as one, the
    # shortest value hidden alone, and a switch the trace would hide in every word.
    headers = f'x-team: the blue team\nx-gateway-token: {token}\nx-tier: goldtier\nx-debug: on'
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    monkeypatch.setenv('ANTHROPIC_CUSTOM_HEADERS', headers)
    scrub = trace_scrubber('/tmp/source.py', set(host_credential('claude').secrets))
    shown = scrub([f'sent {headers}', token, 'team: the blue team', 'tier goldtier', 'the onion'])
    hidden = ['sent [REDACTED]', '[REDACTED]', 'team: [REDACTED]', 'tier [REDACTED]']
    assert shown == [*hidden, 'the onion']
    # The value's hex form on its own, as a command may print it.
    assert scrub([token.encode().hex()]) == ['[REDACTED]']


def test_the_trace_hides_a_custom_header_s_bearer_token_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As the host relay hides an authorization header's token: without its scheme."""
    token = '3f9a1c7e5b2d4f6a8c0e1b3d5f7a9c2e'  # Hex: detection alone does not find it.
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'not-a-real-key')
    monkeypatch.setenv('ANTHROPIC_CUSTOM_HEADERS', f'helicone-auth: Bearer {token}')
    scrub = trace_scrubber('/tmp/source.py', set(host_credential('claude').secrets))
    assert scrub([token, f'Bearer {token}']) == ['[REDACTED]', 'Bearer [REDACTED]']
