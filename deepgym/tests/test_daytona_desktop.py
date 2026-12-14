"""The Linux desktop on Daytona, on the stand-in Daytona client of test_sandboxes.py."""

from types import SimpleNamespace

import pytest

from deepgym import Action, ComputerUseEnvironment
from tests.test_sandboxes import _LOCKDOWN_OK, _STARTED_OK, _daytona_client

MOUSE, KEYBOARD = ('click', 'move', 'drag', 'scroll'), ('type', 'hotkey')


@pytest.mark.parametrize(
    ('action', 'call'),
    [
        (Action(action_type='click', x=1, y=2), 'click'),
        (Action(action_type='double_click', x=1, y=2), 'click'),
        (Action(action_type='right_click', x=1, y=2), 'click'),
        (Action(action_type='move', x=1, y=2), 'move'),
        (Action(action_type='drag', x=1, y=2, to_x=3, to_y=4), 'drag'),
        (Action(action_type='scroll', x=1, y=2, content='down', amount=3), 'scroll'),
        (Action(action_type='type', content='hi'), 'type'),
        (Action(action_type='key', content='ctrl+s'), 'hotkey'),
    ],
    ids=lambda value: getattr(value, 'action_type', value),
)
def test_each_computer_use_call_gets_the_step_deadline(
    monkeypatch: pytest.MonkeyPatch, action: Action, call: str
) -> None:
    dg, client = _daytona_client(monkeypatch, _LOCKDOWN_OK, _STARTED_OK)
    calls: list[tuple[str, object]] = []

    def recorder(name: str) -> object:
        return lambda *args, request_timeout, **kwargs: calls.append((name, request_timeout))

    with dg.session(ComputerUseEnvironment(task='t', timeout_per_step=7)) as session:
        session.start()
        computer = client.boxes[0].computer_use
        computer.mouse = SimpleNamespace(**{name: recorder(name) for name in MOUSE})
        computer.keyboard = SimpleNamespace(**{name: recorder(name) for name in KEYBOARD})
        session.step(action, timeout=2.5)  # the caller's deadline, when it is the shorter
        session.step(action)  # else the step timeout

    (first_call, first), (second_call, second) = calls
    typing = len(action.content) * 0.013 if call == 'type' else 0  # only text gets more
    assert first_call == second_call == call
    assert 0 < first <= 2.5 and second == 7 + typing
