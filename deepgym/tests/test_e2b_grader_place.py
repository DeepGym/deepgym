"""A grader that boots from the snapshot of a machine that the policy ran in. While E2B finds no
place for it, E2B is asked again. Every other sandbox is asked for once."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import SandboxUnreachableError, is_infrastructure_failure
from tests.e2b_clock import time
from tests.e2b_exec_support import Client, open_e2b

_NO_PLACE = 'Failed to place sandbox: placement timed out after 2 attempt(s), please retry'


def _answered(status: int, said: str = _NO_PLACE) -> Exception:
    """The SDK's error for an answer of E2B's API with *status*."""
    error = sys.modules['e2b'].SandboxException(f'{status}: {said}')
    error.status_code = status
    return error


class Api:
    """Asks for sandboxes. E2B's answers to that are the errors in ``plan``, in order, then a
    sandbox each."""

    def __init__(self, box: object, client: Client) -> None:
        self.box, self._client, self.plan = box, client, []
        self.times: list[float] = []
        self.labels: set[str] = set()
        client.create_snapshot = lambda **options: types.SimpleNamespace(snapshot_id='saved')
        sys.modules['e2b'].Sandbox.create = self._create
        sys.modules['e2b'].Sandbox.delete_snapshot = client.deleted.append

    def _create(self, **options: object) -> Client:
        self.times.append(time.monotonic())
        self.labels.add(options['metadata']['deepgym_sandbox'])
        if self.plan:
            raise self.plan.pop(0)
        return self._client

    def grader(self, ran: bool = True) -> object:
        """A sandbox that boots from the box's snapshot, once the policy *ran* in that or not."""
        self.box.policy_ran = ran
        with self.box.snapshot() as name:
            return type(self.box)(name)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Api]:
    for box, client in open_e2b(monkeypatch, tmp_path):
        module = sys.modules[type(box).__module__]
        monkeypatch.setattr(module, 'UNREACHABLE_S', 30)
        monkeypatch.setattr(module, '_AGAIN_S', 0.1)
        yield Api(box, client)


def test_it_is_asked_for_again(api: Api, caplog: pytest.LogCaptureFixture) -> None:
    """Each request has a label and a lifetime of its own."""
    api.plan = [_answered(504), _answered(504)]

    grader = api.grader()

    first, second, last = api.times
    assert second - first >= 0.1 and last - second >= 0.1 and len(api.labels) == 3
    assert 0 <= last - (grader._expires_at - grader.lifetime_s) < 0.1
    assert caplog.text.count(f'{_NO_PLACE}. E2B is asked again') == 2


def test_without_a_place_to_the_end_there_is_no_verdict(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.modules[type(api.box).__module__], 'UNREACHABLE_S', 0.5)
    api.plan = [_answered(504) for _ in range(100)]

    with pytest.raises(SandboxUnreachableError, match='Failed to place sandbox') as failed:
        api.grader()

    assert is_infrastructure_failure(failed.value)
    assert 0.5 <= api.times[-1] - api.times[0] < 5 and len(api.times) > 2


@pytest.mark.parametrize('which', ['a fresh one', 'a plain one', 'a machine without the policy'])
def test_any_other_sandbox_is_asked_for_once(api: Api, which: str) -> None:
    api.plan = [_answered(504)]
    with pytest.raises(SandboxUnreachableError, match='Failed to place sandbox'):
        if which == 'a machine without the policy':
            api.grader(ran=False)
        else:
            type(api.box)(lifetime_s=120 if which == 'a plain one' else None)
    assert len(api.times) == 1


@pytest.mark.parametrize('status', [500, 503, 504])
def test_any_other_answer_ends_it(api: Api, status: int) -> None:
    api.plan = [_answered(status, 'upstream request timeout')]
    with pytest.raises(SandboxUnreachableError, match='upstream request timeout'):
        api.grader()
    assert len(api.times) == 1
