"""Calls of a provider's API. If the provider or the network fails, DeepGym says so by the
provider's name, and by the key's variable if it refuses the key. Whatever else its client raises
goes on as it is."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from deepgym.async_core import AsyncDeepGym
from deepgym.core import DeepGym
from deepgym.exceptions import (
    SandboxError,
    SandboxUnreachableError,
    error_type_for,
    is_infrastructure_failure,
)
from deepgym.models import Environment, MultiTurnEnvironment
from deepgym.qa.evidence import lost_run, short_why
from deepgym.sandboxes import Sandbox, open_sandbox
from deepgym.sandboxes.availability import provider_error
from deepgym.sandboxes.protocol import SandboxResources
from tests.e2b_image_support import Registry, Template, stub_registry  # noqa: F401
from tests.provider_outages import CLIENTS, SAID, client_error, no_sandbox
from tests.sdk_stubs import FAKE_KEY
from tests.test_sandboxes import provider_box

_ENV = Environment(task='t', verifier_code='return 1.0\n')
_EPISODE = MultiTurnEnvironment(task='t', final_verifier_code='return 1.0\n')
_REFUSED = {
    'e2b, a refused key': 'E2B got no valid key (E2B_API_KEY)',
    'modal, a refused key': 'Modal got no valid key (MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)',
}


@pytest.mark.parametrize(('case', 'client'), CLIENTS.items(), ids=CLIENTS)
@pytest.mark.parametrize('ask', ['run', 'session'])
def test_a_client_s_failure_is_named_by_its_provider(
    case: str,
    client: Callable[[pytest.MonkeyPatch], Exception],
    ask: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = 'e2b' if case.startswith('e2b') else 'modal'
    no_sandbox(monkeypatch, client(monkeypatch))
    dg = DeepGym(mode=provider)

    with pytest.raises(SandboxUnreachableError) as failed:
        dg.run(_ENV, 'x') if ask == 'run' else dg.session(_EPISODE)

    name = {'e2b': 'E2B', 'modal': 'Modal'}[provider]
    words = _REFUSED.get(case, f'{name} failed')
    status = '403: ' if 'blocked' in case else ''
    assert str(failed.value).startswith(f'{words}: {status}{SAID}')
    assert is_infrastructure_failure(failed.value)
    assert error_type_for(failed.value) == 'sandbox_error'


def test_a_key_in_a_client_s_words_is_not_in_the_error(monkeypatch: pytest.MonkeyPatch) -> None:
    said = f'401: no such API key: {FAKE_KEY}'
    no_sandbox(
        monkeypatch, client_error(monkeypatch, 'e2b.exceptions', 'AuthenticationException', said)
    )
    with pytest.raises(SandboxUnreachableError) as failed:
        open_sandbox('e2b')
    assert str(failed.value) == (
        'E2B got no valid key (E2B_API_KEY): 401: no such API key: [REDACTED]'
    )


_NOT_SENT = 'it holds a character that no key has'


@pytest.mark.parametrize(
    ('provider', 'raised', 'said'),
    [
        (
            'e2b',
            httpx.LocalProtocolError(f"Invalid header value '{FAKE_KEY}')"),
            'E2B got no valid key (E2B_API_KEY)',
        ),
        (  # as h11 says it, on which E2B's client can run
            'e2b',
            httpx.LocalProtocolError(f"Illegal header value b'{FAKE_KEY}'"),
            'E2B got no valid key (E2B_API_KEY)',
        ),
        (
            'modal',
            ValueError(f"Invalid metadata value: '{FAKE_KEY}'"),
            'Modal got no valid key (MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)',
        ),
        (
            'daytona',
            Exception(f"Failed to create sandbox: Invalid header value b'Bearer {FAKE_KEY}'"),
            'Daytona got no valid key (DAYTONA_API_KEY)',
        ),
        (
            'daytona',
            Exception(
                "Failed to create sandbox: 'latin-1' codec can't encode character '\\u2019' in "
                'position 21: ordinal not in range(256)'
            ),
            'Daytona got no valid key (DAYTONA_API_KEY)',
        ),
    ],
)
def test_nor_is_one_that_cannot_be_sent(provider: str, raised: Exception, said: str) -> None:
    assert str(provider_error(provider, raised)) == f'{said}: {_NOT_SENT}'


@pytest.mark.parametrize('name', ['DAYTONA_API_KEY', 'DAYTONA_JWT_TOKEN'])
def test_nor_is_one_that_daytonas_client_finds_in_an_env_file(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('daytona')
    for variable in ('DAYTONA_API_KEY', 'DAYTONA_JWT_TOKEN', 'DAYTONA_ORGANIZATION_ID'):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv('DAYTONA_API_URL', 'http://127.0.0.1:9')
    monkeypatch.setattr('deepgym.sandboxes.daytona.sandbox.sweep_labelled', lambda *args: None)
    monkeypatch.chdir(tmp_path)
    Path('.env').write_text(f'{name}="{FAKE_KEY}\n{FAKE_KEY}"\nDAYTONA_ORGANIZATION_ID=mine\n')

    with pytest.raises(SandboxUnreachableError) as failed:
        DeepGym(mode='daytona').run(_ENV, 'x')

    assert str(failed.value) == f'Daytona got no valid key (DAYTONA_API_KEY): {_NOT_SENT}'


def test_words_like_that_from_a_gym_are_its_own() -> None:
    assert provider_error('e2b', Exception('build failed: Invalid header value: x')) is None


@pytest.fixture
def e2b_box(monkeypatch: pytest.MonkeyPatch) -> type[Sandbox]:
    """The class of E2B's sandboxes, on a stand-in for its SDK."""
    provider_box(monkeypatch, 'e2b')
    return sys.modules['deepgym.sandboxes.e2b.sandbox'].E2BSandbox


def test_the_classes_of_the_providers_ask_so(
    e2b_box: type[Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    provider_box(monkeypatch, 'modal')
    modal_box = sys.modules['deepgym.sandboxes.modal.sandbox'].ModalSandbox

    def fail(*args: object, **options: object) -> None:
        raise httpx.ConnectTimeout('')

    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'create', fail)
    monkeypatch.setattr(sys.modules['modal'].App, 'lookup', fail)

    # An error that says nothing is named by its class.
    for name, box in (('E2B', e2b_box), ('Modal', modal_box)):
        with pytest.raises(SandboxUnreachableError, match=f'^{name} failed: ConnectTimeout$'):
            box()


def test_a_plain_sandbox_of_e2bs_lives_as_short_as_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """So the question whether E2B works leaves none behind."""
    _, _, created = provider_box(monkeypatch, 'e2b')

    box = sys.modules['deepgym.sandboxes.e2b.sandbox'].E2BSandbox(lifetime_s=120)

    assert box.lifetime_s == created['timeout'] == 120


def test_any_other_error_goes_on_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    own = SandboxError('E2B refused the build')  # DeepGym's word for its cause stands
    own.__cause__ = httpx.ReadTimeout('no answer')
    for error in (
        TypeError('x'),
        ValueError('522 is no template'),
        Exception('Command ended without an end event'),
        client_error(monkeypatch, 'e2b.exceptions', 'NotFoundException'),
        client_error(monkeypatch, 'e2b.exceptions', 'SandboxException', '400: no such template'),
        # Its image's registry gave the page, and the words before it say what for.
        client_error(monkeypatch, 'e2b.exceptions', 'BuildException', 'pulling x: <html>sorry'),
        own,
    ):
        no_sandbox(monkeypatch, error)
        with pytest.raises(type(error)) as failed:
            open_sandbox('e2b')
        assert failed.value is error


@pytest.mark.parametrize(
    ('name', 'status', 'said'),
    [
        ('DaytonaAuthenticationError', 401, 'Daytona got no valid key (DAYTONA_API_KEY): over'),
        ('DaytonaError', 500, 'Daytona failed: over'),
        ('DaytonaForbiddenError', 403, 'Daytona failed: over'),
        # The image or the size of this one may be why.
        ('DaytonaTimeoutError', None, None),
        ('DaytonaError', 400, None),
    ],
)
def test_daytona_is_named_so_too(
    name: str, status: int | None, said: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    daytona = pytest.importorskip('daytona')
    from deepgym.sandboxes.daytona import DaytonaSandbox

    def refuse(params: object, timeout: float) -> None:
        raise getattr(daytona, name)('Failed to create sandbox: over', status_code=status)

    async def refuse_later(params: object) -> None:
        refuse(params, 0)

    client = SimpleNamespace(create=refuse, list=lambda query, request_timeout: [])
    later = SimpleNamespace(create=refuse_later)
    monkeypatch.setattr(AsyncDeepGym, '_init_daytona', lambda self, *config: later)
    monkeypatch.setattr(AsyncDeepGym, '_delete_labelled', AsyncMock(return_value=True))

    for ask, otherwise in (
        (lambda: DaytonaSandbox(client, _ENV), 'Failed to create sandbox: '),
        (
            lambda: asyncio.run(AsyncDeepGym(mode='daytona').run(_ENV, 'x')),
            'Failed to create async sandbox: ',
        ),
    ):
        with pytest.raises(SandboxError) as failed:
            ask()
        assert str(failed.value) == (said or f'{otherwise}Failed to create sandbox: over')
        assert isinstance(failed.value, SandboxUnreachableError) is bool(said)


def test_a_daytona_that_hangs_is_let_go(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its client waits for a listing without end unless told, so each has a limit: the one that
    looks for what a failed create left, too."""
    pytest.importorskip('daytona')
    limits = []

    def hang(params: object, timeout: float) -> None:
        limits.append(timeout)
        raise httpx.ReadTimeout('no answer')

    def listing(query: object, request_timeout: float | None = None) -> list[object]:
        limits.append(request_timeout)
        raise httpx.ReadTimeout('no answer')

    async def hang_later(params: object) -> None:
        raise httpx.ReadTimeout('no answer')

    from deepgym.sandboxes.daytona import DaytonaSandbox

    monkeypatch.setattr('deepgym.sandboxes.daytona.sandbox.sweep_labelled', lambda *args: None)
    with pytest.raises(SandboxUnreachableError):
        DaytonaSandbox(SimpleNamespace(create=hang, list=listing), _ENV)
    later = SimpleNamespace(create=hang_later, list=listing)
    monkeypatch.setattr(AsyncDeepGym, '_init_daytona', lambda self, *config: later)
    monkeypatch.setattr(AsyncDeepGym, '_sweep_labelled', AsyncMock(return_value=True))
    with pytest.raises(SandboxUnreachableError):
        asyncio.run(AsyncDeepGym(mode='daytona').run(_ENV, 'x'))

    assert limits == [60, 10, 10]


_API = {
    'create': lambda box, images: type(box)(),
    'create_snapshot': lambda box, images: box.snapshot().__enter__(),
    'get_info': lambda box, images: images.check_allocation(box, SandboxResources(cpus=1)),
    'template exists': lambda box, images: images.image_template('python:stable'),
    'template get_info': lambda box, images: images.cli_template('a-template'),
    'template build': lambda box, images: images.image_template('python:stable'),
}
"""What DeepGym does that calls E2B's API, by the call."""

_HTML = f"b'<!DOCTYPE html><html><head><style>{'x' * 9000}</style></head></html>'"
_PAGES: dict[str, tuple[Callable[[], Exception], str]] = {
    'read as JSON': (lambda: json.JSONDecodeError('Expecting value', _HTML, 0), 'no JSON'),
    'with no name for its status': (
        lambda: ValueError('522 is not a valid HTTPStatus'),
        'HTTP 522',
    ),
    'in the message': (lambda: RuntimeError(f'502: {_HTML}'), 'HTTP 502'),
    'in place of a refusal': (lambda: RuntimeError(f'403: {_HTML}'), 'HTTP 403'),
    'as if all were well': (lambda: Exception('Body of the request is None'), 'no JSON'),
}
"""How E2B's client reports what a gateway answered, and what DeepGym names of it."""


@pytest.mark.parametrize('call', _API)
@pytest.mark.parametrize('page', [*_PAGES, None])
def test_a_gateway_that_answers_for_e2b(
    registry: Registry,  # noqa: F811
    e2b_box: type[Sandbox],
    call: str,
    page: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The page itself is never a reason to show. Where page is None, E2B answers itself."""
    from deepgym.sandboxes.e2b import images

    status = client_error(monkeypatch, 'e2b.exceptions', 'SandboxException', '500: no answer')
    make, said = _PAGES[page] if page else (lambda: status, 'no answer')
    error = make()

    def fail(*args: object, **options: object) -> None:
        raise error

    sdk = sys.modules['e2b']
    monkeypatch.setattr(sdk, 'Template', Template, raising=False)
    monkeypatch.setattr(sdk, 'BuildException', type('BuildException', (Exception,), {}), False)
    monkeypatch.setattr(sdk, 'SandboxException', type(status))
    box = e2b_box()
    owner = Template if call.startswith('template') else box._sandbox
    owner = sdk.Sandbox if call in ('create', 'get_info') else owner
    monkeypatch.setattr(owner, call.removeprefix('template '), fail, raising=False)

    with pytest.raises(Exception, match=said) as failed:
        _API[call](box, images)

    assert is_infrastructure_failure(failed.value) and '<' not in str(failed.value)
    ended = call == 'template build' and error is status  # by E2B, and DeepGym says of what
    assert str(failed.value).startswith('E2B build requested ' if ended else 'E2B failed: ')


@pytest.mark.parametrize(
    ('said', 'status', 'words'),
    [
        # What the API answered as a whole is a gateway's page.
        ('<html>Bad gateway</html>', 502, 'a gateway or the like answered in its place (HTTP 502)'),
        ('\n<!DOCTYPE html>...', None, 'a gateway or the like answered in its place (a page)'),
        # In words of Daytona's, it is from the registry of the image, whose words stay.
        ('pulling x: 500 <html>', 500, 'pulling x: 500 <html>'),
        ('pulling x: 404 <html>', 400, None),
    ],
)
def test_a_page_is_a_gateways_only_as_the_whole_answer(
    said: str, status: int | None, words: str | None
) -> None:
    error = RuntimeError(f'Failed to create sandbox: {said}')
    error.status_code = status

    named = provider_error('daytona', error)

    assert (named and str(named)) == (words and f'Daytona failed: {words}')


@pytest.mark.parametrize(
    ('make', 'reason'),
    [
        (lambda _: SandboxUnreachableError('E2B is out\nmore'), 'E2B is out'),
        (
            lambda patch: client_error(patch, 'e2b.exceptions', 'SandboxException'),
            f'Unexpected error: {SAID}',
        ),
        (lambda _: httpx.ReadTimeout('no news\r\nmore'), 'Unexpected error: no news'),
        (lambda _: httpx.ReadTimeout(''), 'An unexpected error stopped the grading'),
    ],
)
def test_a_lost_run_says_why_in_a_line(
    make: Callable[[pytest.MonkeyPatch], Exception], reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert short_why(lost_run(make(monkeypatch))) == reason
