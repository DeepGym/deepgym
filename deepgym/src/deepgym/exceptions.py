"""DeepGym exception hierarchy."""

import builtins
import re
import sys

_E2B_STATUS = re.compile(r'(\d{3}): ')
"""How e2b's envd client words an HTTP status it has no exception class for."""

_TRANSPORT_ERRORS = (
    ('httpx', ('TransportError',)),
    ('httpx2', ('TransportError',)),  # the Anthropic and OpenAI SDKs' transport, newer releases
    ('anthropic', ('APIConnectionError',)),
    ('openai', ('APIConnectionError',)),
    (
        'urllib3.exceptions',
        ('ProtocolError', 'NewConnectionError', 'MaxRetryError', 'TimeoutError'),
    ),
    ('requests.exceptions', ('ConnectionError', 'Timeout')),
    ('aiohttp', ('ClientConnectionError',)),
    ('daytona', ('DaytonaConnectionError', 'DaytonaSpotEvictedError', 'DaytonaQueueTimeoutError')),
    (
        'e2b.exceptions',
        (
            'SandboxUnreachableException',
            'TimeoutException',  # API deadline. Commands map theirs to DeepGym TimeoutError.
            'ServiceBusyException',
            'RateLimitException',
            'AuthenticationException',  # our credentials refused; it carries no status
        ),
    ),
    ('pyqwest', ('ReadError', 'WriteError', 'StreamError')),  # e2b's RPC transport
    ('grpclib.exceptions', ('StreamTerminatedError',)),  # modal's
    (
        'modal.exception',
        (
            'ConnectionError',
            'InternalError',
            'InternalFailure',
            'ResourceExhaustedError',
            'ServiceError',
            'AuthError',  # our credentials refused; Modal's status is an Enum, not an int
            'PermissionDeniedError',
        ),
    ),
)
"""Exception classes, by module, that mean the network or the sandbox provider failed.

A module that was never imported can't have raised one, so none is imported here.
"""

_SANDBOX_GONE_ERRORS = (
    ('e2b.exceptions', ('SandboxNotRunningException', 'SandboxNotFoundException')),
)
"""Exception classes, by module, of a provider confirming the sandbox stopped.

e2b raises one with the dropped connection that led it to check as its cause.
"""

_PROVIDER_RECORD_ERRORS = (('daytona', ('DaytonaSpotEvictedError', 'DaytonaQueueTimeoutError')),)
"""Exception classes, by module, of a provider's own record saying it stopped the sandbox (it
evicted it, or timed it out in its queue): see ``DaytonaSandbox._raise_if_stopped``."""

_CONNECT_ERRORS = (
    ('urllib3.exceptions', ('ConnectTimeoutError',)),  # NewConnectionError is one too
    ('httpx', ('ConnectError', 'ConnectTimeout')),
)
"""Exception classes, by module, of a connection never made: refused, its host not found, or
timed out while connecting. Daytona's SDK raises its own error with one as its cause."""

_REFUSALS = (401, 402, 403, 429)
"""HTTP statuses of a provider refusing our credentials (401, 403), payment (402) or rate (429)."""


class DeepGymError(Exception):
    """Base exception for all DeepGym errors."""


class VerifierError(DeepGymError):
    """Raise when verifier output is not valid JSON or the verifier failed to run."""


class InvalidScoreError(VerifierError):
    """Raise when a verifier reports a score that is NaN, infinite, or outside [0, 1]."""


class SandboxError(DeepGymError):
    """Raise when sandbox creation or execution fails."""


class SandboxDiedError(SandboxError):
    """Raise when the sandbox itself stopped during a command (terminated, killed, out of
    memory), as opposed to the provider failing to answer. Code running in it may be why.

    Args:
        message: What happened.
        output: What the command printed first, where the provider returns it, else ''.
    """

    def __init__(self, message: str, output: str = '') -> None:
        super().__init__(message)
        self.output = output


class SandboxUnresponsiveError(SandboxDiedError):
    """Raise when a sandbox that its provider calls running is measured to be broken, after
    something of the policy has run in it. Either it lost a command, and the provider's daemon in
    it is not the one it booted with. Or it gave no answer for a long time, and still gives none
    once a fresh sandbox works. It counts as one that died. A fault of the one machine of the
    provider's under it measures the same."""


class OverdueError(SandboxError):
    """Raise when E2B gave no news of a command for as long as DeepGym waits (see
    :data:`deepgym.sandboxes.e2b.contact.UNREACHABLE_S`), chained to what it answered at first:
    no verdict."""


class SandboxUnreachableError(SandboxError):
    """Raise when the provider gave no answer about a command, or none to trust: its daemon
    hung or can't be reached, before the command started or while it ran. So is a CLI
    supervisor that did not start, died or failed its own setup before it started its CLI,
    or printed a poll the host cannot read then, on the policy's first action; once the
    policy may be why, those are scored (see :func:`deepgym.cli_runtime.execute_cli`). So is a
    container that stopped before the policy's first action in a session, or that Docker's own
    restart stopped.
    Infrastructure, never the policy's doing (see :func:`is_infrastructure_failure`)."""


class ProviderUnavailableError(SandboxUnreachableError):
    """Raise when nothing can be judged and the environment is not to blame: the public registry of
    its image does not answer, the sandbox provider does not work, as QA found by asking it (see
    :class:`~deepgym.qa.outage.QAClient`), or what a provider needs on this machine is missing: its
    CLI with a daemon that answers, its SDK or a key that can be one. So is a model endpoint that
    refuses QA's request, and a second AI that cannot start or leaves no answer to grade."""


class SandboxExpiredError(SandboxError):
    """Raise when the provider retired the sandbox at the end of its lifetime, whatever ran
    in it. Not the policy's doing unless its own actions ran the clock out (see
    :func:`deepgym.session.failure_result`)."""


class AgentReachableError(SandboxError):
    """Raise, chained to what failed, when a call fails that the agent may have made fail: on
    a Windows desktop, where it is an administrator and can break the provider's daemon, or
    hand the grader the archive it unpacks (see :class:`~deepgym.windows_session.WindowsBackend`),
    on an E2B desktop, whose display its own user runs
    (see :class:`~deepgym.sandboxes.e2b.desktop.E2BDesktop`), and on a Linux desktop on
    Daytona, whose apps it runs (see :class:`~deepgym.sandboxes.daytona.desktop.DaytonaDesktop`).

    It counts as what failed does (see :func:`is_infrastructure_failure`), but for a provider
    failure once the agent sent an action (see ``Session._charged``): that is the agent's
    judged 0 named ``kind`` (see :class:`PolicyProviderError`), unless the provider's own
    records prove it (:func:`provider_proven`).
    """

    kind = 'desktop_action_failure'


class PolicyProviderError(SandboxError):
    """Raise when a provider failure under an :class:`AgentReachableError` is charged to the
    agent: its judged 0, named ``kind``. No cause is chained to it, so neither
    :func:`is_infrastructure_failure` nor the agents read it as the provider's: *behind* is
    only the name of that failure (see :func:`infrastructure_failure_kind`)."""

    def __init__(
        self, message: str, kind: str = AgentReachableError.kind, behind: str | None = None
    ) -> None:
        super().__init__(message)
        # Pickle sets both back after building one from the message alone.
        self.kind, self.behind = kind, behind


class TimeoutError(DeepGymError):
    """Raise when execution exceeds the configured timeout."""


class LoginLimitError(DeepGymError):
    """Raise when the login that a model is asked with has reached its limit: until that is over,
    each further request would end the same way."""


class SessionClosedError(DeepGymError):
    """Raise when a session is used after close(): its sandbox may already be deleted."""


class ActionError(DeepGymError):
    """Raise when the environment rejects an agent's action (not allowed, unknown key)."""


class IncompatibleTaskError(DeepGymError):
    """Raise when the task can't run on the backend or with the agent chosen for it (a
    desktop task on a backend with no display, a CLI agent on a task that allows no shell).
    DeepGym refuses it before the agent acts, so it is never the policy's doing: no verdict.
    """


class NoVerdictError(DeepGymError):
    """Raise when a run got no verdict (its sandbox or verifier failed), so it has no reward.

    Args:
        reason: What failed, kept as ``reason``.
        advice: What the caller can do about it, added to the message.
        why: What failed in one line for a log, kept as ``why``.
    """

    def __init__(self, reason: str, advice: str = '', why: str = '') -> None:
        super().__init__(f'{reason} {advice}'.strip())
        self.reason = reason
        self.why = why


def error_type_for(exc: BaseException) -> str:
    """Name the failure for a zero-score result.

    A :class:`VerifierError` over a :class:`TimeoutError` is a ``timeout`` too: a slow
    sandbox runs a verifier's time out as well, so that is no error of the verifier's own.
    """
    late = exc.__cause__ if isinstance(exc, VerifierError) else exc
    if isinstance(late, TimeoutError):
        return 'timeout'
    if isinstance(exc, InvalidScoreError):
        return 'invalid_score'
    if isinstance(exc, PolicyProviderError):
        return exc.kind
    if isinstance(exc, SandboxError):
        return 'sandbox_error'
    if isinstance(exc, IncompatibleTaskError):
        return 'incompatible_task'
    if isinstance(exc, LoginLimitError):
        return 'login_limit'
    if isinstance(exc, DeepGymError):
        return 'verifier_error'
    return 'unknown_error'


def is_infrastructure_failure(exc: BaseException) -> bool:
    """Return True if *exc* is a failure of the network or the sandbox provider.

    That is a connection or transport error, a provider call timing out, a provider HTTP
    status :func:`is_provider_fault_status` names (5xx, 429, our credentials or payment
    refused), or the provider evicting
    the sandbox, anywhere along the exception's ``__cause__`` chain. Such a run got no
    verdict, and trainers keep it out of training.

    Anything else is the policy's doing and is scored: a command or verifier that ran out
    of time, a sandbox the provider reports gone or stopped after the policy acted, a
    failed write, garbage output. DeepGym's ``TimeoutError`` and a provider confirming the
    sandbox stopped (:class:`SandboxDiedError`, or the provider's own exception) end the
    walk, whatever their causes.

    ponytail: a provider 5xx caused by a policy that exhausted its sandbox still reads as
    infrastructure, but on E2B where the sandbox is measured to be broken
    (:class:`SandboxUnresponsiveError`); the masked-rate warning in
    :mod:`deepgym.integrations.reward` shows it.
    """
    return infrastructure_failure_kind(exc) is not None


def infrastructure_failure_kind(exc: BaseException) -> str | None:
    """Identify the transport exception or provider status behind a masked result."""
    gone = _loaded(_SANDBOX_GONE_ERRORS)
    transport = _loaded(_TRANSPORT_ERRORS)
    while exc is not None:
        if isinstance(exc, (TimeoutError, SandboxDiedError, *gone)):
            return None
        if isinstance(exc, SandboxUnreachableError):  # often only the words for its cause
            cause = exc.__cause__ and infrastructure_failure_kind(exc.__cause__)
            return cause or type(exc).__name__
        if isinstance(exc, (ConnectionError, builtins.TimeoutError, *transport)):
            return type(exc).__name__
        status = _status_code(exc)
        if status is not None and is_provider_fault_status(status):
            return f'HTTP {status}'
        exc = exc.__cause__
    return None


def provider_proven(exc: BaseException) -> bool:
    """Return True if the provider's own record, which no code in the sandbox can fake, says
    it stopped the sandbox (evicted it, or timed it out in its queue), anywhere along *exc*'s
    ``__cause__`` chain."""
    proven = _loaded(_PROVIDER_RECORD_ERRORS)
    while exc is not None:
        if isinstance(exc, proven):
            return True
        exc = exc.__cause__
    return False


def never_connected(exc: BaseException) -> bool:
    """Return True if the call that raised *exc* never connected (see ``_CONNECT_ERRORS``),
    anywhere along its ``__cause__`` chain: its request never reached the sandbox."""
    connect = _loaded(_CONNECT_ERRORS)
    while exc is not None:
        if isinstance(exc, connect):
            return True
        exc = exc.__cause__
    return False


def provider_refused(exc: BaseException) -> bool:
    """Return True if the provider refused the call, with a status in ``_REFUSALS``, anywhere
    along *exc*'s ``__cause__`` chain."""
    while exc is not None:
        if _status_code(exc) in _REFUSALS:
            return True
        exc = exc.__cause__
    return False


def is_provider_fault_status(status: int) -> bool:
    """Return True if HTTP *status* from a provider is never the policy's doing.

    That is the provider's own failure (5xx, 429) or the provider refusing our credentials
    (401, 403) or payment (402). The API agents and the CLI stream readers both use this
    rule. A 408 is not in it: Daytona's toolbox answers 408 to a command call that timed
    out, and a command that ran past its time is the policy's.
    """
    return status >= 500 or status in _REFUSALS


def _loaded(table: tuple[tuple[str, tuple[str, ...]], ...]) -> tuple[type, ...]:
    """Return the classes *table* names from modules already imported."""
    return tuple(
        error
        for module, names in table
        if module in sys.modules
        for name in names
        if isinstance(error := getattr(sys.modules[module], name, None), type)
    )


def _status_code(exc: BaseException) -> int | None:
    """Return the HTTP status *exc* carries, as provider SDK, httpx and aiohttp errors do.

    e2b gives an envd status it has no class for (a 503, say) only in the message.
    """
    response = getattr(exc, 'response', None)
    for status in (getattr(exc, 'status_code', None), getattr(response, 'status_code', None)):
        if isinstance(status, int):
            return status
    status = getattr(exc, 'status', None)  # aiohttp
    if isinstance(status, int):
        return status
    if type(exc).__module__.startswith('e2b') and (match := _E2B_STATUS.match(str(exc))):
        return int(match.group(1))
    return None
