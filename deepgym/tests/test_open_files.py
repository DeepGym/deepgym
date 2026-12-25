"""The ``deepgym`` command raises its own limit on open files, and never lowers it."""

import resource
import subprocess
import sys

import pytest

from deepgym.open_files import allow_many_open_files

FILES, UNLIMITED = resource.RLIMIT_NOFILE, resource.RLIM_INFINITY


@pytest.mark.parametrize(
    ('soft', 'hard', 'raised'),
    [
        (256, UNLIMITED, 10_240),
        (1024, 1_048_576, 10_240),
        (256, 4096, 4096),
        (4096, 4096, None),
        (20_000, UNLIMITED, None),
        (UNLIMITED, UNLIMITED, None),
    ],
)
def test_the_limit_goes_up_to_what_the_system_allows_and_never_down(
    monkeypatch, soft: int, hard: int, raised: int | None
) -> None:
    asked = []
    monkeypatch.setattr(resource, 'getrlimit', lambda what: (soft, hard))
    monkeypatch.setattr(resource, 'setrlimit', lambda what, limits: asked.append((what, limits)))
    allow_many_open_files()
    assert asked == ([] if raised is None else [(FILES, (raised, hard))])


@pytest.mark.parametrize('refusal', [ValueError('not allowed'), PermissionError(1, 'no')])
def test_a_limit_that_may_not_be_raised_stays_without_a_word(monkeypatch, capfd, refusal) -> None:
    def refuse(what: int, limits: tuple[int, int]) -> None:
        raise refusal

    monkeypatch.setattr(resource, 'getrlimit', lambda what: (256, UNLIMITED))
    monkeypatch.setattr(resource, 'setrlimit', refuse)
    allow_many_open_files()
    assert capfd.readouterr() == ('', '')


def test_a_system_without_such_limits_is_left_alone(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, 'resource', None)  # as on Windows
    allow_many_open_files()


STARTED_WITH_FEW = """
import resource, sys
from deepgym import cli

limit = resource.RLIMIT_NOFILE
resource.setrlimit(limit, (128, resource.getrlimit(limit)[1]))
cli._COMMANDS['list'] = lambda args: print(resource.getrlimit(limit)[0])
sys.argv = ['deepgym', 'list']
cli.main()
"""


def test_the_command_has_its_files_before_it_does_anything() -> None:
    hard = resource.getrlimit(FILES)[1]
    run = subprocess.run(
        [sys.executable, '-c', STARTED_WITH_FEW], capture_output=True, text=True, timeout=60
    )
    assert run.stdout == f'{10_240 if hard == UNLIMITED else min(hard, 10_240)}\n', run.stderr
