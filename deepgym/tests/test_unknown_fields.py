"""A name that an environment has no field for: what the warning says, where, and who gets none."""

from __future__ import annotations

import json
import linecache
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

import pytest
from pydantic import (
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    model_validator,
    root_validator,
)

from deepgym import unknown_fields
from deepgym.api.routes import _env_view
from deepgym.api.schemas import CreateSessionRequest
from deepgym.models import Environment, MultiTurnEnvironment

one_turn = partial(Environment, task='t', verifier_code='return 1.0')
session = partial(MultiTurnEnvironment, task='t')


class Coloured(Environment):
    colour: str = 'red'


class Takes(Environment):
    """Its ``__init__`` takes two names that it doesn't pass on, one by hand."""

    def __init__(self, folder: str, **fields: Any) -> None:
        fields.pop('colour', None)
        super().__init__(task=folder, verifier_code='return 1.0', **fields)


class TakesMore(Takes):
    def __init__(self, *, size: int = 1, **fields: Any) -> None:
        super().__init__('folder', **fields)


class Gives(Environment):
    """Its own ``__init__`` is wrong, not the call, which gives this name to something else."""

    def __init__(self, **fields: Any) -> None:
        fields['tags'] = [str(fields['max_step'])]
        super().__init__(**{**fields, 'max_step': 3}, task='t', verifier_code='return 1.0')


class Suite:
    """Something else, whose ``__init__`` hands names on to an environment."""

    def __init__(self, **fields: Any) -> None:
        self.gym = one_turn(**fields)


class Fixed(Environment):
    image: ClassVar[str] = 'python:3.12'


class Reads(Environment):
    """Its ``__init__`` reads two names, one in a function, and hands them on all the same."""

    def __init__(self, **fields: Any) -> None:
        def size() -> list[object]:
            return [value for name, value in fields.items() if name in {'size', 'length'}]

        super().__init__(task=f'{fields["colour"]} {size()}', verifier_code='return 1', **fields)


class Keeps(Environment):
    model_config = ConfigDict(extra='allow')


class Before(Environment):
    @model_validator(mode='before')
    @classmethod
    def read_colour(cls, data: dict[str, Any]) -> dict[str, Any]:
        return {'task': data['colour'], **data}


class Around(Environment):
    @model_validator(mode='wrap')
    @classmethod
    def read_colour(cls, data: dict[str, Any], build: Callable[[object], Around]) -> Around:
        return build({'task': data['colour'], **data})


class Aliased(Environment):
    shade: str = Field(default='red', alias='colour')


class Shows(Environment):
    @computed_field
    @property
    def colour(self) -> str:
        return 'red'


class Chooses(Environment):
    def __new__(cls, colour: str = 'red', **_: object) -> Chooses:
        return super().__new__(cls)


@pytest.fixture(autouse=True)
def _nothing_said_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(unknown_fields, '_said', set())


def _warned(make: Callable[[], object]) -> list[warnings.WarningMessage]:
    """All that *make* warns of, also what Python would show only once."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter('always')
        make()
    return said


_BUILD = "Build its folder with deepgym.sandboxes.build_image and give the result as 'image'."
_SETUP = "MultiTurnEnvironment has 'setup_script' for shell commands and 'setup_code' for Python."


@pytest.mark.parametrize(
    ('make', 'name', 'advice'),
    [
        (one_turn, 'case_timout', "Did you mean 'case_timeout'?"),
        (one_turn, 'timeout_per_step', "Use 'timeout'."),
        (one_turn, 'verifier', "Use 'verifier_code'."),
        (one_turn, 'final_verifier_code', "Use 'verifier_code'."),
        (one_turn, 'docker_image', "Use 'image'."),
        (one_turn, 'dockerfile', _BUILD),
        (one_turn, 'files', "MultiTurnEnvironment has 'files'."),
        (one_turn, 'max_step', "MultiTurnEnvironment has 'max_steps'."),
        (one_turn, 'setup', _SETUP),
        (one_turn, 'verified', ''),
        (partial(Fixed, task='t', verifier_code='return 1.0'), 'image', "Environment has 'image'."),
        (session, 'timeout', "Use 'timeout_per_step'."),
        (session, 'timout', "Use 'timeout_per_step'."),
        (session, 'step_timeout', "Use 'timeout_per_step'."),
        (session, 'setup', _SETUP),
        (session, 'tool', "Did you mean 'tools'?"),
        (session, 'verifier', "Use 'final_verifier_code'."),
        (session, 'verifier_path', "Use 'final_verifier_code'."),
        (session, 'dockerfile', _BUILD),
        (session, 'support_files', "Environment has 'support_files'."),
        (
            session,
            'case_timeout',
            "Put the call into 'with case_timeout(seconds):' in the verifier.",
        ),
        (session, 'api_key', ''),
    ],
)
def test_it_says_what_to_use_and_no_value(
    make: partial[Environment | MultiTurnEnvironment], name: str, advice: str
) -> None:
    (said,) = _warned(lambda: make(**{name: 'sk-made-up'}))

    text = f'{make.func.__name__} has no field {name!r}, so it is ignored. {advice}'
    assert str(said.message) == text.rstrip()


@pytest.mark.parametrize(
    ('make', 'start'),
    [
        (lambda: Environment(task='t', verifier_code='return 1.0', max_step=3), '(lambda: Env'),
        (lambda: Coloured(task='t', verifier_code='return 1.0', max_step=3), '(lambda: Coloured'),
        (lambda: Takes('folder', max_step=3), '(lambda: Takes('),
        (lambda: TakesMore(max_step=3), '(lambda: TakesMore('),
        (lambda: Gives(max_step=5), "super().__init__(**{**fields, 'max_step': 3}"),
        (lambda: Suite(max_step=3), 'self.gym = one_turn(**fields)'),
    ],
    ids=[
        'the class',
        'a subclass',
        'its own __init__',
        'two of them',
        'a wrong __init__',
        'something else',
    ],
)
def test_it_points_at_the_line_that_calls_the_class(make: Callable[[], object], start: str) -> None:
    (said,) = _warned(make)

    assert linecache.getline(said.filename, said.lineno).strip().startswith(start)


def test_it_comes_before_an_environment_is_refused() -> None:
    def refused() -> None:
        with pytest.raises(ValidationError, match='verifier_code or verifier_path must be'):
            Environment(task='t', verifier='return 1.0')

    (said,) = _warned(refused)

    assert "Use 'verifier_code'." in str(said.message)


def test_a_batch_warns_once_for_each_class_and_name() -> None:
    def batch() -> None:
        for _ in range(3):
            session(timeout=600, max_step=3)
            one_turn(max_step=3)

    assert [str(said.message).split(',')[0] for said in _warned(batch)] == [
        "MultiTurnEnvironment has no field 'timeout'",
        "MultiTurnEnvironment has no field 'max_step'",
        "Environment has no field 'max_step'",
    ]


def test_as_an_error_it_comes_at_every_call() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        for _ in range(2):
            with pytest.raises(UserWarning, match="no field 'max_step'"):
                session(max_step=3)

    assert len(_warned(lambda: session(max_step=3))) == 1


def _with_an_old_validator() -> Environment:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)

        class Old(Environment):
            @root_validator(pre=True)
            @classmethod
            def read_colour(cls, data: dict[str, Any]) -> dict[str, Any]:
                return {'task': data['colour'], **data}

    return Old(verifier_code='return 1.0', colour='red')


@pytest.mark.parametrize(
    'make',
    [
        partial(Coloured, task='t', verifier_code='return 1.0', colour='red'),
        partial(Takes, 'folder', colour='red'),
        partial(TakesMore, size=2, colour='red'),
        partial(Reads, colour='red', size=2),
        partial(Keeps, task='t', verifier_code='return 1.0', colour='red'),
        partial(Before, verifier_code='return 1.0', colour='red'),
        partial(Around, verifier_code='return 1.0', colour='red'),
        _with_an_old_validator,
        partial(Aliased, task='t', verifier_code='return 1.0', colour='red'),
        partial(Chooses, task='t', verifier_code='return 1.0', colour='red'),
        lambda: Shows(**Shows(task='t', verifier_code='return 1.0').model_dump()),
        lambda: Environment(**_env_view('3f2a', one_turn())),
    ],
    ids=[
        'a field of its own',
        'its __init__ takes it',
        'both of its __init__ take one',
        'its __init__ reads it',
        'extra fields are allowed',
        'a validator before',
        'a validator around',
        'an old validator',
        'an alias',
        'its __new__ takes it',
        'its own dump',
        'from the server',
    ],
)
def test_a_name_that_is_of_use_gives_no_warning(make: Callable[[], object]) -> None:
    assert not _warned(make)


_DATA = {'task': 't', 'max_step': 3}


@pytest.mark.parametrize(
    'read',
    [
        lambda: MultiTurnEnvironment.model_validate(_DATA),
        lambda: MultiTurnEnvironment.model_validate_json(json.dumps(_DATA)),
        lambda: CreateSessionRequest(environment=_DATA),
        lambda: Takes.model_validate({'folder': 't', 'max_step': 3}),
    ],
    ids=['an object', 'JSON', 'a request to the server', 'a class with its own __init__'],
)
def test_what_is_read_from_data_gives_no_warning(read: Callable[[], object]) -> None:
    assert not _warned(read)


def test_data_is_read_as_strictly_as_ever() -> None:
    read = partial(MultiTurnEnvironment.model_validate_json, strict=True)

    assert read('{"task": "t", "allowed_actions": ["done"]}').allowed_actions == {'done'}
    with pytest.raises(ValidationError, match='max_steps'):
        read('{"task": "t", "max_steps": "3"}')
