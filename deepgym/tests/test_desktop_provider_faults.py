"""Which failures of Daytona's own under a desktop call have no verdict, on Windows and the
Linux desktop, on the stand-ins of test_desktop_first_action.py. A 502 and a read that timed
out may be the agent's doing once its first action is sent, so they are its judged 0
(``desktop_action_failure``). A connection never made never is. Daytona refusing our key,
payment or rate (401, 402, 403, 429) is the agent's only on Windows once an action of its was
delivered, since an administrator can answer with those statuses from a toolbox of its own."""

import pytest

from deepgym import Action
from deepgym.agents.base import provider_failed
from deepgym.exceptions import SandboxError
from tests.test_desktop_first_action import (
    CLICK,
    _session,
    clock,  # noqa: F401 - the fixture, used by name
    daytona,
    transport,
)
from tests.test_exceptions import _caused_by
from tests.test_windows_verdicts import _failing

WAIT = Action(action_type='wait', amount=1)


def _retries_out() -> BaseException:
    """A connection refused each time, as urllib3 reports it once its retries ran out and
    Daytona's SDK wraps it."""
    refused = transport.NewConnectionError(None, 'Connection refused')
    retried = _caused_by(transport.MaxRetryError(None, '/computeruse', refused), refused)
    return _caused_by(daytona.DaytonaError('Max retries exceeded'), retried)


# Each as Daytona's SDK raises it: its own error, from the transport's where there is one.
FAULTS = {
    'retries_out': _retries_out,
    'refused': lambda: _caused_by(
        daytona.DaytonaConnectionError('refused'),
        transport.NewConnectionError(None, 'Connection refused'),
    ),
    'connect_timeout': lambda: _caused_by(
        daytona.DaytonaConnectionTimeoutError('connect timed out'),
        transport.ConnectTimeoutError('connect timed out'),
    ),
    '401': lambda: daytona.DaytonaAuthenticationError('Unauthorized', status_code=401),
    '402': lambda: daytona.DaytonaError('Payment required', status_code=402),
    '403': lambda: daytona.DaytonaForbiddenError('Forbidden', status_code=403),
    '429': lambda: daytona.DaytonaRateLimitError('Too many requests', status_code=429),
    '502': lambda: daytona.DaytonaBadGatewayError('Bad gateway', status_code=502),
    'read_timeout': lambda: _caused_by(
        daytona.DaytonaConnectionTimeoutError('read timed out'),
        transport.ReadTimeoutError(None, '/computeruse', 'read timed out'),
    ),
}
# What a judged 0 calls each: the status of an answer, else the SDK's error.
NAMES = {'read_timeout': 'DaytonaConnectionTimeoutError'}
NEVER_CONNECTED = ('retries_out', 'refused', 'connect_timeout')
REFUSALS = ('401', '402', '403', '429')
# When the call fails: under the screen after a first wait (nothing sent), under the first
# click (sent, not delivered), or under a second click (one delivered).
MOMENTS = ['nothing_sent', 'first_click', 'one_delivered']


@pytest.mark.parametrize('moment', MOMENTS)
@pytest.mark.parametrize('fault', list(FAULTS))
@pytest.mark.parametrize('provider', ['windows', 'daytona'])
@pytest.mark.usefixtures('clock')
def test_a_daytona_failure_is_the_agents_only_where_it_may_cause_it(
    provider: str, fault: str, moment: str, request: pytest.FixtureRequest
) -> None:
    with _session(provider, request) as (session, put):
        session.start()
        if moment == 'one_delivered':
            session.step(CLICK)
        put('screen' if moment == 'nothing_sent' else 'click', _failing(FAULTS[fault]()))
        with pytest.raises(SandboxError) as raised:
            session.step(WAIT if moment == 'nothing_sent' else CLICK)
        result = session.score()

    agents = fault not in REFUSALS or (provider == 'windows' and moment == 'one_delivered')
    judged = moment != 'nothing_sent' and fault not in NEVER_CONNECTED and agents
    assert (result.has_verdict, provider_failed(raised.value)) == (judged, not judged)
    assert result.error_type == ('desktop_action_failure' if judged else 'sandbox_error')
    if judged:
        assert result.metrics == {'failure_kind': NAMES.get(fault, f'HTTP {fault}')}
