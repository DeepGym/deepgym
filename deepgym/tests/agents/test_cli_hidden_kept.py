"""What a CLI run hid (its key, and a token glued to it on stderr) is kept in `hidden` on the
session's trajectory, for later redactions of the episode. A copy in the process keeps it, a
pickle leaves it out, and nothing shows it: not a repr, a dump, `vars()`, `__dict__`, `dict()`,
iteration or a pickle of the trajectory, of its copies or of what holds it, nor a log line of
the run. One pickled by 0.8.2, before `hidden`, loads with none, and records and pickles
again."""

import copy
import json
import logging
import pickle
from pathlib import Path

import pytest
from pydantic import BaseModel

from deepgym.agents import Budget, ClaudeCodeAgent
from deepgym.agents.base import play_episode
from deepgym.console.episode_store import EpisodeStore, record_episode
from deepgym.models import Action, MultiTurnEnvironment, Observation, Trajectory
from deepgym.session import Session
from deepgym.traces.redacted import redact_trajectory
from tests.agents.test_cli_found_when_hidden import GITHUB, KEY
from tests.agents.test_cli_reply import _ReplyGrader, claude, keyed, prints

SECRETS = (KEY, GITHUB[4:])  # the key and the token's body


def _ran(monkeypatch: pytest.MonkeyPatch, holder: str) -> BaseModel:
    """The holder of what a run hid: the session's trajectory, an agent's result that holds
    it, or the agent's result as returned, whose redacted trajectory keeps it."""
    prints(monkeypatch, [f'curl: (22) auth failed with {KEY}{GITHUB}', *claude('Done.')])
    env = MultiTurnEnvironment(task='Find it', cli_provider_egress=True)
    session = Session(env, _ReplyGrader())
    result, _ = play_episode(session, keyed(ClaudeCodeAgent), task='Find it', budget=Budget())
    trajectory = session.trajectory
    return {
        'trajectory': trajectory,
        'result': result.model_copy(update={'trajectory': trajectory}),
        'returned result': result,
    }[holder]


def _copies(model: BaseModel) -> dict[str, BaseModel]:
    return {
        'copy.copy': copy.copy(model),
        'copy.deepcopy': copy.deepcopy(model),
        'model_copy': model.model_copy(),
        'model_copy(deep=True)': model.model_copy(deep=True),
    }


def _walked(value: object) -> object:
    """How caller code may serialize what json cannot: an object by its ``__dict__``."""
    return getattr(value, '__dict__', repr(value))


def _ways_out(model: BaseModel) -> dict[str, str]:
    """Each way code outside the library may print, serialize or walk *model*."""
    pickles = {
        f'pickle {protocol}': pickle.dumps(model, protocol=protocol).decode('latin-1')
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    }
    return {
        'repr': repr(model),
        'str': str(model),
        'model_dump': repr(model.model_dump()),
        'model_dump_json': model.model_dump_json(),
        'vars()': repr(vars(model)),
        '__dict__': repr(model.__dict__),
        'dict()': repr(dict(model)),
        'iteration': repr(list(model)),
        'json.dumps(vars())': json.dumps(vars(model), default=str),
        'json.dumps, walking __dict__': json.dumps(model, default=_walked),
        **pickles,
    }


@pytest.mark.parametrize('holder', ['trajectory', 'result', 'returned result'])
def test_nothing_shows_what_a_run_hid(monkeypatch: pytest.MonkeyPatch, holder: str) -> None:
    model = _ran(monkeypatch, holder)
    kept = getattr(model, 'trajectory', model).hidden
    assert all(any(secret in value for value in kept) for secret in SECRETS)

    shown = {
        f'{way} of {label}': text
        for label, item in {'the model': model, **_copies(model)}.items()
        for way, text in _ways_out(item).items()
    }
    assert [name for name, text in shown.items() if any(s in text for s in SECRETS)] == []


def test_a_copy_keeps_what_a_run_hid_a_pickle_does_not_and_the_original_keeps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The original's set must stay whole: every later redaction of the episode starts from it.
    trajectory = _ran(monkeypatch, 'trajectory')
    before = set(trajectory.hidden)

    copies = _copies(trajectory)
    loaded = pickle.loads(pickle.dumps(trajectory))  # the test's own pickle, made here

    assert before and trajectory.hidden == before
    assert [label for label, item in copies.items() if item.hidden != before] == []
    assert loaded.hidden == set() and loaded.model_dump() == trajectory.model_dump()


def test_what_a_run_hid_reaches_no_log_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    _ran(monkeypatch, 'trajectory')

    assert [s for s in SECRETS if s in caplog.text] == []


def test_a_trajectory_pickled_by_0_8_2_records_and_pickles_again(tmp_path: Path) -> None:
    shown = Observation(content='done', step=0)
    trajectory = Trajectory(steps=[(shown, Action(action_type='code', content='ls'))])
    # As its pickle from 0.8.2, which has no private attributes (None), loads.
    old = Trajectory.__new__(Trajectory)
    old.__setstate__({**trajectory.__getstate__(), '__pydantic_private__': None})

    recorded = EpisodeStore(tmp_path / 'c.db').get(record_episode(old, db_path=tmp_path / 'c.db'))

    assert old.hidden == set() and redact_trajectory(old)[0] == redact_trajectory(trajectory)[0]
    assert recorded is not None and pickle.loads(pickle.dumps(old)) == trajectory
