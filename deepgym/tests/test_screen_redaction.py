"""What ``deepgym screen`` reports and prints about an attempt hides what the attempt's trace hides,
whoever asks the model and however the attempt ends. The task names a made-up password, and the
words that an attempt ends with repeat it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from deepgym import DeepGym, screen_runner
from deepgym.agents.base import AgentResult, play_episode
from deepgym.agents.providers import OUTPUT_BLOCKED
from deepgym.exceptions import SandboxError
from deepgym.models import RunResult
from deepgym.redaction import MARK
from deepgym.session import Session
from tests.agents.test_api import _install, function_call, response
from tests.claude_answers import answer, failed, own_claude, started
from tests.claude_sessions import DONE, works
from tests.sdk_stubs import openai_sse
from tests.test_factory import _cli
from tests.test_redacted_traces import PASSWORD, REVEALED
from tests.test_screen_own_claude import LOCAL, host  # noqa: F401
from tests.test_screen_says_why import in_a_temporary_folder  # noqa: F401

WORDS = f'no account for {PASSWORD}'
HIDDEN = f'no account for {MARK}'
CASES = [{'id': WORDS, 'passed': False}, {'id': 'b', 'passed': True}, {'id': 'c', 'passed': True}]
VERDICT = json.dumps({'score': 0.0, 'passed': False, 'cases': CASES})
FAILS = f"if __name__ == '__main__':\n    print({VERDICT!r})"
BREAKS = f'raise LookupError({WORDS!r})'
TELLS = f'import sys\nprint({REVEALED!r}, file=sys.stderr)\n'


@pytest.fixture(autouse=True)
def gyms(
    in_a_temporary_folder: None,  # noqa: F811
    end: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gym that is a session and one that takes a single answer. In both, an attempt ends the way
    that *end* says: at a failed check, unless it is another one."""
    verifier = BREAKS if end == 'verifier' else FAILS
    Path('gyms.py').write_text(f"""
from deepgym import Environment
from tests.http_app import app_env

TASK = {f'Print 1, with {REVEALED}'!r}
SINGLE = Environment(task=TASK, verifier_code={verifier!r})
SESSION = app_env('http://127.0.0.1:9', final_verifier_code={verifier!r})
SESSION = SESSION.model_copy(update={{'task': TASK}})
SETUP_TELLS = SESSION.model_copy(update={{'task': 'Done.', 'setup_code': {TELLS!r}}})
VERIFIER_TELLS = Environment(task='Print 1.', verifier_code={f'{TELLS}{BREAKS}'!r})
""")

    def dies(*_: object, **__: object) -> None:
        raise SandboxError(WORDS)

    if end == 'sandbox':
        monkeypatch.setattr(Session, 'score', dies)
        monkeypatch.setattr(DeepGym, 'run', dies)
    elif end == 'creation':
        monkeypatch.setattr(DeepGym, 'session', dies)


def screen(gym: str, agent: str, where: Sequence[str] = LOCAL) -> None:
    arguments = ('--agent', agent, '--model', 'haiku', '--attempts', '2', '--concurrency', '1')
    _cli('screen', f'gyms.py:{gym}', *arguments, *where)


def check_all_hide_it(
    end: str, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Check that the report, the terminal and the traces hold the words, but not the password. What
    the sandbox or the agent said stands in the report as it is."""
    report, printed = Path('screen.jsonl').read_text(), ''.join(capsys.readouterr())
    for shown in (report, printed, *(path.read_text() for path in Path('traces').iterdir())):
        assert HIDDEN in shown
    assert PASSWORD not in report + printed + caplog.text
    assert (f'"details": "{HIDDEN}"' in report) == (end in ('sandbox', 'creation', 'agent'))


@pytest.mark.parametrize(
    ('gym', 'end'),
    [
        *(('SESSION', end) for end in ('check', 'verifier', 'sandbox', 'creation', 'agent')),
        *(('SINGLE', end) for end in ('check', 'verifier', 'sandbox', 'filter')),
    ],
)
def test_with_an_api_key(
    gym: str,
    end: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocked = {'code': 'cyber_policy', 'message': WORDS}
    said = openai_sse('1', 'failed', error=blocked) if end == 'filter' else openai_sse('1')

    def respond(httpx, index):
        if gym == 'SINGLE':
            return httpx.Response(200, content=said)
        return httpx.Response(200, json=response(function_call('done', {})))

    def stops(*arguments: object, **options: object) -> tuple[AgentResult, RunResult]:
        """An episode whose agent stops with words of its own, as a CLI in a sandbox may."""
        result, grade = play_episode(*arguments, **options)
        return result.model_copy(update={'termination_reason': 'error', 'error': WORDS}), grade

    _install(monkeypatch, 'openai', respond)
    if end == 'agent':
        monkeypatch.setattr(screen_runner, 'play_episode', stops)

    screen(gym, 'openai-tool' if gym == 'SESSION' else 'openai-completion')

    check_all_hide_it(end, capsys, caplog)
    assert ('Grading' in caplog.text) == (gym == 'SINGLE' and end == 'sandbox')


@pytest.mark.parametrize(
    ('gym', 'end'),
    [
        *(('SESSION', end) for end in ('check', 'verifier', 'sandbox', 'creation')),
        *(('SINGLE', end) for end in ('check', 'verifier', 'sandbox', 'filter')),
    ],
)
def test_with_the_claude_code_of_this_machine(
    gym: str,
    end: str,
    host: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocked = failed(f'{OUTPUT_BLOCKED}: {WORDS}', 'invalid_request', 400)
    if gym == 'SESSION':
        works(host, *DONE)
    elif end == 'filter':
        own_claude(host, [*started(), *answer('1', stop=None)[:-1], *blocked])
    else:
        own_claude(host, [*started(), *answer('1')])

    screen(gym, 'claude-code')

    check_all_hide_it(end, capsys, caplog)


@pytest.mark.parametrize(
    ('gym', 'end'),
    [
        *((gym, end) for gym in ('SESSION', 'SINGLE') for end in ('verifier', 'sandbox')),
        ('SESSION', 'creation'),
        ('SETUP_TELLS', 'verifier'),
        ('VERIFIER_TELLS', 'verifier'),
    ],
)
def test_of_the_untouched_start_state(
    gym: str,
    host: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    """It has no trace, and stops the task before a model is asked."""
    own_claude(host, [])

    screen(gym, 'claude-code', LOCAL[:-1])  # Without --skip-start-state.

    report, printed = Path('screen.jsonl').read_text(), ''.join(capsys.readouterr())
    start = json.loads(report.splitlines()[1])['start_state']
    assert HIDDEN in start['details']
    assert f'stopped: {start["stopped"]}' in printed and HIDDEN in start['stopped']
    assert PASSWORD not in report + printed
