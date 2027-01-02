"""What a sandbox provider's client raised, in words that name the provider, and whether the
provider works at all."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from deepgym.error_text import error_text
from deepgym.exceptions import (
    DeepGymError,
    SandboxError,
    SandboxUnreachableError,
    is_infrastructure_failure,
)
from deepgym.sandboxes.image_steps import setup_failure
from deepgym.sandboxes.protocol import Sandbox

KEYS = {
    'e2b': ('E2B', ('E2B_API_KEY',)),
    'modal': ('Modal', ('MODAL_TOKEN_ID', 'MODAL_TOKEN_SECRET')),
    'daytona': ('Daytona', ('DAYTONA_API_KEY',)),
}
"""Each provider with a key: its name, and the variables that hold the key."""

UPDATE_E2B = 'pip uninstall -y protobuf-py protobuf-py-pure && pip install -U e2b'
"""Updates E2B's client, and repairs one that pip updated. The client needs protobuf-py, whose files
moved to protobuf-py-pure in 0.7: pip writes those, then deletes them with the old protobuf-py."""

_KEY_REFUSED = frozenset({'AuthenticationException', 'AuthError', 'DaytonaAuthenticationError'})
"""The errors of E2B, Modal and Daytona for a key that is missing or not valid."""

_NOT_CREATED = 'Failed to create sandbox: '
"""What Daytona's client puts before the answer of its API."""

_NOT_SENT = re.compile("(?:Invalid|Illegal) (?:header|metadata) value|'latin-1' codec can't encode")
"""What each client says of a key with a character that can't be sent. Most go on with the key."""

_PAGE = re.compile(r"(?:(\d{3}): b['\"])?\s*<(?:!doctype|html|head|body)\b", re.I)
"""A web page as all that a provider's API answered, with the status that E2B's client puts before
it. A page within other words is from what an environment names, such as its image's registry."""

_NO_STATUS = re.compile(r'(\d{3}) is not a valid HTTPStatus')
_NO_BODY = 'Body of the request is None'
"""What E2B's client says of a status that only gateways use (522, say), and of a page or nothing
where E2B answers 201 with JSON."""


def _gateway(exc: Exception) -> str | None:
    """What answered in a provider's place, such as a gateway in front of it, if *exc* is how a
    client reports that: the status where it has one, never the page. A provider's own answers are
    JSON, and E2B's client reads some pages as that."""
    said = str(exc).removeprefix(_NOT_CREATED)
    if isinstance(exc, json.JSONDecodeError) or (type(exc) is Exception and said == _NO_BODY):
        return 'no JSON'
    if isinstance(exc, ValueError) and (status := _NO_STATUS.match(said)):
        return f'HTTP {status[1]}'
    if not (page := _PAGE.match(said)):
        return None
    status = page[1] or getattr(exc, 'status_code', None)
    return f'HTTP {status}' if status else 'a page'


def provider_error(provider: str, exc: Exception) -> SandboxUnreachableError | None:
    """The error to raise from *exc*, with which a call of *provider*'s API ended, if the provider,
    its key or the network failed. None for any other, such as a bug."""
    name, variables = KEYS[provider]
    not_sent = _NOT_SENT.match(str(exc).removeprefix(_NOT_CREATED))
    if not_sent:
        said = 'it holds a character that no key has'
    elif page := _gateway(exc):
        said = f'a gateway or the like answered in its place ({page})'
    elif is_infrastructure_failure(exc):
        said = error_text(exc).removeprefix(_NOT_CREATED) or type(exc).__name__
    else:
        return None
    failed = 'failed'
    if not_sent or type(exc).__name__ in _KEY_REFUSED:
        failed = f'got no valid key ({" and ".join(variables)})'
    return SandboxUnreachableError(f'{name} {failed}: {said}')


@contextmanager
def provider_api(provider: str) -> Iterator[None]:
    """Calls of *provider*'s API. Never a command in a sandbox: what ran there before may be why it
    fails, whatever the error.

    Raises:
        SandboxUnreachableError: In place of its client's error, if the provider or the network
            failed. Any other error is raised as it is.
    """
    try:
        yield
    except DeepGymError:
        raise
    except Exception as exc:
        if error := provider_error(provider, exc):
            raise error from exc
        raise


def try_plain(open_plain: Callable[[], Sandbox]) -> None:
    """Try a provider, whatever one environment met there: the plain sandbox that *open_plain*
    asks for has to start and run a command.

    Raises:
        SandboxError: If the command fails. Anything else that opening it or running that raises.
    """
    box = open_plain()
    try:
        ran = box.exec('true', timeout=60)
    finally:
        box.delete()
    if ran.exit_code:
        raise SandboxError(f'A plain sandbox ran no command: {setup_failure(ran.output)}')
