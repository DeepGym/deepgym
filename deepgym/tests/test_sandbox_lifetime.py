"""How long E2B keeps a sandbox, and where a session records it.

E2B keeps a sandbox for at most as long as the account's plan allows. It refuses a longer
lifetime instead of shortening it, and its refusal names the plan's own limit.
"""

import logging
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from deepgym import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxExpiredError
from deepgym.models import MultiTurnEnvironment
from deepgym.session import SandboxBackend, Session, SessionBackend
from deepgym.traces import AgentMeta, load_trace
from tests.test_sandboxes import _USERS, FakeSandbox, _past_lifetime, provider_box

HOUR = 3600
E2B_LOGGER = 'deepgym.sandboxes.e2b.sandbox'


def e2b_sandbox_class(
    monkeypatch: pytest.MonkeyPatch, refusal: Callable[[int], str | None]
) -> tuple[type, list[int]]:
    """Return the E2B provider on a stand-in SDK that refuses a sandbox when *refusal* says so.

    *refusal* is given the lifetime asked for, in seconds. It returns E2B's message, or None
    to open the sandbox.

    Returns:
        The provider's sandbox class, and each lifetime its SDK was asked for.
    """
    box, _, _ = provider_box(monkeypatch, 'e2b')  # installs the stand-in SDK
    sdk = sys.modules['e2b']
    create, asked = sdk.Sandbox.create, []

    def create_or_refuse(**options: object) -> object:
        asked.append(options['timeout'])
        if message := refusal(options['timeout']):
            raise sdk.SandboxException(f'400: {message}')  # how E2B's SDK words an API error
        return create(**options)

    monkeypatch.setattr(sdk.Sandbox, 'create', create_or_refuse)
    return type(box), asked


def plan_of(hours: int) -> Callable[[int], str | None]:
    """Return the refusal of an E2B plan that keeps a sandbox for *hours* at most."""

    def refusal(seconds: int) -> str | None:
        # E2B's own words, copied from a real refusal of a longer lifetime.
        return f'Timeout cannot be greater than {hours} hours' if seconds > hours * HOUR else None

    return refusal


@pytest.mark.parametrize(
    ('plan_hours', 'asked_for', 'notices'),
    [(24, [24 * HOUR] * 2, 0), (1, [24 * HOUR, HOUR, HOUR], 1)],
    ids=['a-24-hour-plan', 'a-1-hour-plan'],
)
def test_e2b_keeps_a_sandbox_as_long_as_its_plan_allows(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    plan_hours: int,
    asked_for: list[int],
    notices: int,
) -> None:
    sandbox_class, asked = e2b_sandbox_class(monkeypatch, plan_of(plan_hours))

    with caplog.at_level(logging.WARNING, logger=E2B_LOGGER):
        boxes = [sandbox_class(), sandbox_class()]

    assert asked == asked_for
    assert [box.lifetime_s for box in boxes] == [plan_hours * HOUR] * 2
    # A lifetime shorter than the one asked for is never taken silently, but not said each time.
    said = [record.getMessage() for record in caplog.records if record.name == E2B_LOGGER]
    assert [f'limits sandboxes to {plan_hours} h' in line for line in said] == [True] * notices


def test_e2b_raises_a_refusal_that_is_not_about_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox_class, asked = e2b_sandbox_class(monkeypatch, lambda seconds: 'template not found')

    with pytest.raises(sys.modules['e2b'].SandboxException, match='template not found'):
        sandbox_class()

    assert asked == [24 * HOUR]


def test_e2b_asks_for_a_shorter_lifetime_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    always = 'Timeout cannot be greater than 1 hours'
    sandbox_class, asked = e2b_sandbox_class(monkeypatch, lambda seconds: always)

    with pytest.raises(sys.modules['e2b'].SandboxException, match=always):
        sandbox_class()

    assert asked == [24 * HOUR, HOUR]


def test_e2b_waits_for_a_command_as_long_as_its_sandbox_lives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox_class, _ = e2b_sandbox_class(monkeypatch, plan_of(1))
    box = sandbox_class()
    run, waits = box._sandbox.commands.run, []

    def timed(command: str, **options: object) -> object:
        waits.append(options['timeout'])
        return run(command, **options)

    monkeypatch.setattr(box._sandbox.commands, 'run', timed)

    box.exec('true')  # a command with no deadline of its own

    assert waits == [HOUR]


def test_a_sandbox_e2b_retired_at_its_plan_lifetime_expired_rather_than_died(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox_class, _ = e2b_sandbox_class(monkeypatch, plan_of(1))
    box = sandbox_class()

    def gone(*args: object, **kwargs: object) -> None:
        raise sys.modules['e2b'].SandboxNotRunningException('the sandbox was not found')

    monkeypatch.setattr(box._sandbox.commands, 'run', gone)

    def deleted(**options: object) -> None:
        raise sys.modules['e2b'].SandboxNotFoundException('no such sandbox')

    monkeypatch.setattr(box._sandbox, 'get_info', deleted, raising=False)

    with pytest.raises(SandboxDiedError):
        box.exec('ls', timeout=5)
    _past_lifetime(monkeypatch, HOUR)
    with pytest.raises(SandboxExpiredError, match='lifetime'):
        box.exec('ls', timeout=5)


def test_a_session_records_the_lifetime_its_sandbox_was_granted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sandbox_class, _ = e2b_sandbox_class(monkeypatch, plan_of(1))
    monkeypatch.setattr('deepgym.core.check_provider', lambda provider: None)
    monkeypatch.setattr(
        'deepgym.core.open_sandbox', lambda provider, image, egress: sandbox_class('base')
    )
    monkeypatch.setenv('DEEPGYM_TRACES_DIR', str(tmp_path))
    client = DeepGym(mode='e2b')

    with client.trace(MultiTurnEnvironment(task='task'), AgentMeta(name='agent')) as traced:
        traced.start()
        result = traced.score()

    assert result.sandbox_lifetime_s == HOUR
    assert load_trace(traced.path).result.sandbox_lifetime_s == HOUR


class OwnSandbox:
    """A caller's own sandbox class, written before the protocol had ``lifetime_s``."""

    id = 'own'
    network_blocked = True

    def __init__(self) -> None:
        answers = FakeSandbox(True, [_USERS])  # a session's setup commands need their answers
        self.exec, self.upload, self.delete = answers.exec, answers.upload, answers.delete


class OwnTimedSandbox(OwnSandbox):
    lifetime_s = HOUR  # named on the class, as the Modal provider names its own


class OwnBackend(SandboxBackend):
    """A caller's own backend class, written before the protocol had ``sandbox_lifetime_s``."""

    sandbox_id = 'own'

    def __init__(self) -> None:  # it opens no sandbox
        pass


@pytest.mark.parametrize(
    ('backend', 'lifetime'),
    [
        (lambda: SandboxBackend(OwnSandbox()), None),
        (lambda: SandboxBackend(OwnTimedSandbox()), HOUR),
        (OwnBackend, None),
    ],
    ids=['sandbox-class-without-one', 'sandbox-class-with-one', 'backend-class-without-one'],
)
def test_a_session_records_the_lifetime_that_a_callers_own_class_names(
    backend: Callable[[], SessionBackend], lifetime: int | None
) -> None:
    session = Session(MultiTurnEnvironment(task='task'), backend())

    assert session.score().sandbox_lifetime_s == lifetime
