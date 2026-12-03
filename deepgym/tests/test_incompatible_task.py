"""A task the chosen backend or agent can't run is refused before the agent acts, as
``incompatible_task``: no verdict, and never filed as the verifier's failure.

Each test drives the code path that refuses, then reads the refusal the way ``run_batch``
and the DeepGym UI record it (:func:`~deepgym.sandbox.error_result`).
"""

import asyncio
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

from deepgym import AsyncDeepGym, DeepGym
from deepgym.exceptions import DeepGymError
from deepgym.models import Action, MultiTurnEnvironment, RunResult
from deepgym.sandbox import error_result
from deepgym.sandboxes import build_image
from deepgym.session import LocalBackend, SandboxBackend, Session, SessionBackend
from tests.test_benchmark_routing import Delegating
from tests.test_cli_runtime import request
from tests.test_sandboxes import _USERS, FakeSandbox

_CLICK = Action(action_type='click', x=1, y=1)


def _sandbox_without_desktop() -> SandboxBackend:
    return SandboxBackend(FakeSandbox(False, [_USERS]))


def _refused(run: Callable[[], object]) -> RunResult:
    """The result of a run that *run* refused, as error_result records it."""
    with pytest.raises(DeepGymError) as raised:
        run()
    return error_result(raised.value)


def _assert_incompatible(result: RunResult) -> None:
    assert (result.error_type, result.has_verdict) == ('incompatible_task', False)


_NO_DISPLAY = pytest.mark.parametrize(
    'make', [LocalBackend, _sandbox_without_desktop], ids=['local', 'sandbox']
)
"""The backends with no display: the local one, and a sandbox opened without a desktop."""


@_NO_DISPLAY
def test_a_desktop_task_on_a_backend_with_no_display_is_refused_at_start(
    make: Callable[[], SessionBackend],
) -> None:
    with Session(MultiTurnEnvironment(task='task', desktop=True), make()) as session:
        _assert_incompatible(_refused(session.start))


@_NO_DISPLAY
@pytest.mark.parametrize(
    'use',
    [lambda backend: backend.act(_CLICK), lambda backend: backend.screenshot()],
    ids=['act', 'screenshot'],
)
def test_a_backend_with_no_display_refuses_gui_work(
    make: Callable[[], SessionBackend], use: Callable[[SessionBackend], object]
) -> None:
    with closing(make()) as backend:
        _assert_incompatible(_refused(lambda: use(backend)))


@pytest.mark.parametrize(
    ('env', 'make', 'argv'),
    [
        (
            MultiTurnEnvironment(task='task', allowed_actions={'write_file', 'done'}),
            LocalBackend,
            ('claude', '-p', 'task'),
        ),
        (MultiTurnEnvironment(task='task'), LocalBackend, ('claude', '-p', 'task')),
        (
            MultiTurnEnvironment(task='task', cli_provider_egress=True),
            _sandbox_without_desktop,
            ('bash', '-c', 'claude -p "$1"', '--', 'task'),
        ),
    ],
    ids=['no-shell', 'no-provider-egress', 'wrapped-cli-with-web-search-off'],
)
def test_a_cli_agent_the_task_cannot_run_is_refused_before_its_cli_starts(
    env: MultiTurnEnvironment, make: Callable[[], SessionBackend], argv: tuple[str, ...]
) -> None:
    with Session(env, make()) as session:
        session.start()
        result = _refused(lambda: session.run_cli(request(argv=argv), lambda event: None))
        assert session.trajectory.steps == []
    _assert_incompatible(result)


def test_a_multi_turn_task_given_one_answer_gets_no_verdict_in_a_batch() -> None:
    env = MultiTurnEnvironment(task='task')
    batches = [
        DeepGym(mode='local').run_batch(env, ['answer']),
        asyncio.run(AsyncDeepGym(mode='local').run_batch(env, ['answer'])),
    ]
    for batch in batches:
        _assert_incompatible(batch.results[0])


def test_a_suite_that_needs_an_agent_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        'deepgym.registry.load_suite', lambda suite: [MultiTurnEnvironment(task='task')]
    )
    _assert_incompatible(_refused(lambda: DeepGym(mode='local').eval('agents', {})))
    _assert_incompatible(
        _refused(lambda: asyncio.run(AsyncDeepGym(mode='local').eval('agents', {})))
    )


def test_a_task_that_scores_itself_gets_no_verdict_through_the_http_api() -> None:
    client = AsyncDeepGym(api_url='http://127.0.0.1:9')
    batch = asyncio.run(client.run_batch(Delegating(), ['patch']))
    _assert_incompatible(batch.results[0])


@pytest.mark.parametrize('backend', ['daytona', 'local', 'modal', 'e2b'])
def test_an_image_to_build_is_refused_on_a_backend_that_boots_registry_images_only(
    backend: str, tmp_path: Path
) -> None:
    _assert_incompatible(_refused(lambda: build_image(backend, tmp_path)))
