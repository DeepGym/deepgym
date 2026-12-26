"""E2B's front end answers in place of a sandbox: an HTTP status that the SDK has no error of its
own for, or a web page. That says nothing of a command, a file or a snapshot. DeepGym asks again,
and what stays lost is no doing of the policy's."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from deepgym.exceptions import (
    SandboxError,
    SandboxUnresponsiveError,
    is_infrastructure_failure,
)
from deepgym.sandboxes.protocol import ExecResult
from deepgym.session import failure_result
from tests.e2b_exec_support import CONTACT, STREAM, Client, lost_in, open_touched, page

_ANSWERS: dict[str, Callable[[], Exception]] = {
    'a status without a name': page,
    'a 404': lambda: sys.modules['e2b'].NotFoundException('404 page not found'),
    'no body': lambda: Exception('Body of the request is None'),
    'a page where JSON was due': lambda: json.JSONDecodeError('Expecting value', '<html>', 0),
}
"""How the SDK reports each. Its classes are the stand-in's of the test that runs."""

_IN_PLACE = pytest.mark.parametrize('answer', _ANSWERS.values(), ids=_ANSWERS)


def _refusal(said: str) -> Exception:
    """The SDK's error for a 400, one of the kinds that it has a name for."""
    named = type('InvalidArgumentException', (sys.modules['e2b'].SandboxException,), {})
    return named(said)


_TO_A_QUESTION = {**_ANSWERS, 'a 400': lambda: _refusal('<html>Bad request</html>')}
_ASKED = pytest.mark.parametrize('answer', _TO_A_QUESTION.values(), ids=_TO_A_QUESTION)


@pytest.fixture
def e2b(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[object, Client]]:
    yield from open_touched(monkeypatch, tmp_path)


def _sent(client: Client, answer: Callable[[], Exception]) -> None:
    """The next command sent gets *answer*, and is not started."""
    run = client.commands.run

    def instead(script: str, **options: object) -> None:
        client.commands.run = run
        raise answer()

    client.commands.run = instead


@_IN_PLACE
def test_at_a_start_there_is_no_verdict(
    e2b: tuple[object, Client], answer: Callable[[], Exception]
) -> None:
    box, client = e2b
    _sent(client, answer)

    lost = lost_in(box, 'true')

    assert 'may have run already' in str(lost)
    assert not failure_result(lost, 'box').has_verdict


def test_a_command_that_did_start_is_found(e2b: tuple[object, Client]) -> None:
    box, client = e2b
    run = client.commands.run

    def started(script: str, **options: object) -> None:
        client.commands.run = run
        run(script, **options)
        raise page()

    client.commands.run = started
    assert box.exec('sleep 0.3; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')


def test_on_its_stream_it_runs_on(e2b: tuple[object, Client]) -> None:
    box, client = e2b
    client.plan = ['paged:0.1']
    assert box.exec('sleep 0.4; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')


@_ASKED
def test_to_questions_they_are_asked_again(
    e2b: tuple[object, Client], answer: Callable[[], Exception]
) -> None:
    box, client = e2b
    client.plan, client.answers = ['drop:0.1'], [answer() for _ in range(5)]
    assert box.exec('sleep 0.8; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')
    assert not client.answers


@_ASKED
def test_to_a_question_while_its_stream_is_open_it_runs_on(
    e2b: tuple[object, Client], monkeypatch: pytest.MonkeyPatch, answer: Callable[[], Exception]
) -> None:
    box, client = e2b
    monkeypatch.setattr(sys.modules[STREAM], 'WATCH_S', 0.1)
    client.answers = [answer()]
    assert box.exec('sleep 0.6; echo out; exit 3', timeout=30) == ExecResult(3, 'out\n')
    assert not client.answers


@_ASKED
def test_to_the_question_for_the_daemon_a_lost_command_stays_e2bs(
    e2b: tuple[object, Client], answer: Callable[[], Exception]
) -> None:
    box, client = e2b
    client.plan, client.answers = ['lost'], [None, *(answer() for _ in range(5))]
    assert not isinstance(lost_in(box, 'true'), SandboxUnresponsiveError)
    assert not client.answers


@_ASKED
@pytest.mark.parametrize('works', [True, False])
def test_as_the_only_answer_it_is_none(
    e2b: tuple[object, Client],
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[], Exception],
    works: bool,
) -> None:
    """For as long as DeepGym waits, and still once a fresh sandbox works."""
    box, client = e2b
    monkeypatch.setattr(sys.modules[CONTACT], 'UNREACHABLE_S', 0.5)
    box._works = lambda: works
    client.plan, client.answers = ['paged:0.1'], [answer() for _ in range(100)]
    assert isinstance(lost_in(box, 'sleep 5'), SandboxUnresponsiveError) is works


def test_a_refusal_of_the_command_is_an_answer(e2b: tuple[object, Client]) -> None:
    """E2B's daemon answers 400 for a work directory that is gone, say."""
    box, client = e2b
    _sent(client, lambda: _refusal("cwd '/app' does not exist"))
    with pytest.raises(sys.modules['e2b'].SandboxException, match='does not exist') as refused:
        box.exec('true', timeout=30)
    assert not is_infrastructure_failure(refused.value)
    assert failure_result(refused.value, 'box').has_verdict


def test_it_is_said_what_e2b_answered(e2b: tuple[object, Client]) -> None:
    box, client = e2b
    _sent(client, page)
    with pytest.raises(SandboxError, match="E2B's answer says nothing of the command: Code.INTER"):
        box.exec('true', timeout=30)
