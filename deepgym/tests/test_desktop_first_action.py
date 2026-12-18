"""The agent's first action on each desktop provider: E2B, Windows and the Linux desktop on
Daytona, on the stand-ins of test_e2b_desktop.py, windows_stand_in.py and test_sandboxes.py,
whose calls take time on a fake clock. A type action gets the time its text needs, and the
window with no verdict ends when the first action is sent, any but a wait, a screenshot or
done, which send nothing: a display failure under it, or under its screenshot, is the
agent's judged 0 (``desktop_action_failure``), while one as the session starts, or under a
first action that sends nothing, stays no verdict, as a connection never made always does."""

import shlex
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest

from deepgym import Action, ComputerUseEnvironment
from deepgym.agents.base import provider_failed
from deepgym.exceptions import SandboxError
from deepgym.sandbox import error_result
from deepgym.sandboxes.protocol import ExecResult, SandboxTimeoutError
from tests.test_e2b_desktop import _CAPTURE, _LOCK, _START, desktop  # noqa: F401
from tests.test_exceptions import _caused_by
from tests.test_sandboxes import _LOCKDOWN_OK, _STARTED_OK, _daytona_client
from tests.test_windows_session import BAD_GATEWAY, _env
from tests.test_windows_verdicts import _failing
from tests.windows_stand_in import windows_client

daytona = pytest.importorskip('daytona')
transport = pytest.importorskip('urllib3.exceptions')  # what Daytona's toolbox client raises

PROVIDERS = ['e2b', 'windows', 'daytona']
PASS = ('DEEPGYM_DEADLINE', '{"score": 1.0, "passed": true}')
CLICK = Action(action_type='click', x=1, y=1)
# Each first action. Only the first three send the desktop anything: a failure can come under
# their own call, or under the screen after any of them.
FIRST = {
    'click': CLICK,
    'key': Action(action_type='key', content='ctrl+s'),
    'type': Action(action_type='type', content='x'),
    'wait': Action(action_type='wait', amount=1),
    'screenshot': Action(action_type='screenshot'),
    'done': Action(action_type='done'),
}
SENT = ('click', 'key', 'type')
# 3,000 characters each provider types in far more than a 1 s step timeout: xdotool waits up
# to 12 ms per character, Daytona 13 ms for each Enter, its slowest key.
TEXT = {'e2b': 'x' * 3000, 'windows': '\n' * 3000, 'daytona': '\n' * 3000}
SECONDS_PER_CHARACTER = {'e2b': 0.012, 'windows': 0.013, 'daytona': 0.013}

Put = Callable[[str, object], None]


@contextmanager
def _session(
    provider: str, request: pytest.FixtureRequest, **env: object
) -> Iterator[tuple[object, Put]]:
    """Open a session on *provider*'s stand-in, its environment updated with *env*; yield it
    and ``put(call, handler)``, which makes *handler* answer the desktop's ``start``,
    ``click``, ``key``, ``type`` or ``screen`` calls. A command handler on E2B takes the
    command and its deadline, a computer-use one on Daytona its arguments and
    ``request_timeout``. On Daytona, ``put('evicted', when)`` writes Daytona's own record that
    it evicted the sandbox."""
    monkeypatch = request.getfixturevalue('monkeypatch')
    if provider == 'e2b':
        dg, fake, _ = request.getfixturevalue('desktop')
        fake.answers.extend([_LOCK, _START, _CAPTURE, PASS])
        env = ComputerUseEnvironment(task='t', final_verifier_code='print(1)', **env)
        needles = {
            'start': _START[0], 'click': 'xdotool mousemove', 'key': 'xdotool key',
            'type': 'xdotool type',
        }  # fmt: skip
        handlers: dict[str, Callable[..., object]] = {}
        answer = fake.exec

        def exec_(command: str, **kwargs: object) -> ExecResult:
            for call, handler in handlers.items():
                if needles.get(call, _CAPTURE[0]) in command:
                    return handler(command, float(shlex.split(command)[2]))
            return answer(command, **kwargs)

        monkeypatch.setattr(fake, 'exec', exec_)
        with dg.session(env) as session:
            yield session, handlers.__setitem__
        return
    if provider == 'windows':
        dg, client = windows_client(monkeypatch)
        env = _env(**env)
    else:
        dg, client = _daytona_client(monkeypatch, _LOCKDOWN_OK, _STARTED_OK, PASS)
        env = ComputerUseEnvironment(task='t', final_verifier_code='print(1)', **env)
    with dg.session(env) as session:
        box = client.boxes[0]
        if provider == 'daytona':  # the record Daytona keeps, which the Windows stand-in has
            box.refresh_data, box.state = (lambda: None), 'started'
            box.spot_evicted_at = box.queue_timed_out_at = None
        computer_use = box.computer_use
        keyboard = {name: (lambda *args, **kwargs: None) for name in ('type', 'hotkey', 'press')}
        computer_use.keyboard = SimpleNamespace(**keyboard)
        places = {
            'start': (computer_use, 'start'),
            'click': (computer_use.mouse, 'click'),
            'key': (computer_use.keyboard, 'hotkey'),
            'type': (computer_use.keyboard, 'type'),
            'screen': (computer_use.screenshot, 'take_compressed'),
            'evicted': (box, 'spot_evicted_at'),
        }
        yield session, lambda call, handler: setattr(*places[call], handler)


def _fail(provider: str, failure: str = 'display') -> Callable[..., object]:
    """A handler whose call fails as each provider's does: a display that fails (an E2B
    command that exits 1, a Daytona call answered with a 502), a connection never made, or a
    request sent that got no answer in time (``read_timeout``: on E2B, a command that ran
    past its deadline). Daytona's SDK raises its own error from the transport's."""
    if provider == 'e2b':
        if failure == 'display':
            return lambda command, limit: ExecResult(1, "Can't open display: :0")
        timeout = SandboxTimeoutError('no answer in time')
        return _failing(httpx.ConnectError('refused') if failure == 'connect' else timeout)
    errors = {
        'display': BAD_GATEWAY,
        'connect': _caused_by(daytona.DaytonaConnectionError('refused'), httpx.ConnectError('no')),
        'read_timeout': _caused_by(
            daytona.DaytonaConnectionTimeoutError('read timed out'),
            transport.ReadTimeoutError(None, '/computeruse', 'read timed out'),
        ),
    }
    return _failing(errors[failure])


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The session's clock, which only the stand-ins and its waits move."""
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    fake = SimpleNamespace(
        monotonic=lambda: now[0], perf_counter=time.perf_counter, sleep=sleep, time=time.time
    )
    monkeypatch.setattr(sys.modules['deepgym.session'], 'time', fake)
    return now


@pytest.mark.parametrize(('budget', 'graded'), [(None, True), (600, True), (20, False)])
@pytest.mark.parametrize('provider', PROVIDERS)
def test_a_long_first_type_gets_the_time_its_text_needs(
    provider: str,
    budget: float | None,
    graded: bool,
    clock: list[float],
    request: pytest.FixtureRequest,
) -> None:
    """Within the agent's own time budget, if it has one: past it, the text runs out of time.
    The step timeout is 1 s, so the time per character is what lets the text through."""
    text = TEXT[provider]
    needs = len(text) * SECONDS_PER_CHARACTER[provider]

    def typist(*args: object, request_timeout: float | None = None) -> ExecResult:
        limit = args[-1] if provider == 'e2b' else request_timeout
        if limit < needs:  # past the deadline: an E2B command's, or a Daytona request's
            slow = SandboxTimeoutError if provider == 'e2b' else TimeoutError
            raise slow(f'typing needs {needs}s, and the call had {limit}s')
        clock[0] += needs
        return ExecResult(0, '')

    with _session(provider, request, timeout_per_step=1) as (session, put):
        session.start()
        put('type', typist)
        if graded:
            session.step(Action(action_type='type', content=text), timeout=budget)
        else:
            with pytest.raises(SandboxError):
                session.step(Action(action_type='type', content=text), timeout=budget)
        result = session.score()

    if graded:
        assert result.has_verdict and result.passed
    else:
        assert (result.has_verdict, result.error_type) == (True, 'desktop_action_failure')


@pytest.mark.parametrize('failure', ['display', 'connect', 'read_timeout'])
@pytest.mark.parametrize(
    ('first', 'call'), [*((name, name) for name in SENT), *((name, 'screen') for name in FIRST)]
)
@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.usefixtures('clock')
def test_a_display_failure_under_the_first_action_is_its_judged_0(
    provider: str, first: str, call: str, failure: str, request: pytest.FixtureRequest
) -> None:
    """Once the action is sent: under a first wait, screenshot or done, which send nothing,
    it has no verdict, nor has a connection never made, at any step."""
    with _session(provider, request) as (session, put):
        session.start()
        put(call, _fail(provider, failure))  # the first action itself, or the screen after it
        with pytest.raises((SandboxError, httpx.ConnectError)) as raised:  # E2B's, as it is
            session.step(FIRST[first])
        result = session.score()

    judged = first in SENT and failure != 'connect'
    assert (result.has_verdict, provider_failed(raised.value)) == (judged, not judged)
    if judged:
        assert result.error_type == 'desktop_action_failure'


@pytest.mark.parametrize('before', ['click', 'wait'])
@pytest.mark.parametrize('provider', PROVIDERS)
@pytest.mark.usefixtures('clock')
def test_a_failure_under_a_later_wait_is_judged_once_an_action_was_sent(
    provider: str, before: str, request: pytest.FixtureRequest
) -> None:
    """A step on the record ends the window only if it sent the desktop something."""
    with _session(provider, request) as (session, put):
        session.start()
        session.step(FIRST[before])
        put('screen', _fail(provider))
        with pytest.raises(SandboxError):
            session.step(FIRST['wait'])
        result = session.score()

    judged = before == 'click'
    assert result.has_verdict == judged
    assert result.error_type == ('desktop_action_failure' if judged else 'sandbox_error')


@pytest.mark.parametrize('call', ['click', 'screen'])
@pytest.mark.parametrize('provider', ['windows', 'daytona'])
def test_an_eviction_daytona_records_under_the_first_action_has_no_verdict(
    provider: str, call: str, request: pytest.FixtureRequest
) -> None:
    """Daytona's own record, which no code in the sandbox can fake, stays the provider's,
    raised as DeepGym's error on both desktops."""
    with _session(provider, request) as (session, put):
        session.start()
        put('evicted', '2026-12-14T00:00:00Z')
        put(call, _failing(BAD_GATEWAY))  # the first action itself, or the screen after it
        with pytest.raises(SandboxError) as raised:
            session.step(CLICK)
        result = session.score()

    assert provider_failed(raised.value)
    assert (result.has_verdict, result.error_type) == (False, 'sandbox_error')


@pytest.mark.parametrize('call', ['start', 'screen'])
@pytest.mark.parametrize('provider', PROVIDERS)
def test_a_failure_as_the_session_starts_has_no_verdict(
    provider: str, call: str, request: pytest.FixtureRequest
) -> None:
    with pytest.raises(SandboxError) as raised:
        with _session(provider, request) as (session, put):
            put(call, _fail(provider))  # the desktop, or the first screenshot
            session.start()

    assert not error_result(raised.value).has_verdict
