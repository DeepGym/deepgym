"""An image whose build fails while other runs wait for it: who builds once more, and who gets
which error."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import pytest

from deepgym.exceptions import IncompatibleTaskError, SandboxError, is_infrastructure_failure
from deepgym.sandboxes.image_steps import REFUSAL
from tests.e2b_account import until
from tests.e2b_builds_support import (  # noqa: F401
    E2B,
    build,
    e2b_that_builds,
    in_line,
    stopped_clock,
    stub_registry,
)
from tests.left_threads import begun


def _failure(why: str) -> Exception:
    return sys.modules['e2b'].BuildException(why)


@pytest.mark.parametrize(
    ('why', 'printed', 'kind', 'builds'),
    [
        ('exit status 3', [], SandboxError, 2),
        ('exit status 1', [f'{REFUSAL}it has no bash'], IncompatibleTaskError, 1),
        ('Memory must be at most 8192', [], IncompatibleTaskError, 1),
    ],
    ids=['a step', 'not for us', 'too big'],
)
def test_who_waited_gets_the_error_of_the_last_build(
    e2b: E2B,  # noqa: F811 - the fixture imported above
    why: str,
    printed: list[str],
    kind: type[Exception],
    builds: int,
) -> None:
    from deepgym.sandboxes.e2b.builds import failures

    e2b.printed = printed
    runs = [begun(build) for _ in range(4)]
    until(lambda: len(e2b.came) == 4)

    for number in range(builds):
        e2b.end(_failure(f'{why} in build {number}'))

    errors = [run.exception(30) for run in runs]
    ((*noted,),) = failures.values()
    first, last = str(noted[0]), str(noted[-1])
    assert sorted(map(str, errors)) == sorted([first, last, last, last])
    assert (printed or [f'{why} in build {builds - 1}'])[0] in last
    assert {type(error) for error in errors} == {kind} and len(e2b.asked) == builds
    assert not any(map(is_infrastructure_failure, errors))
    assert [failure.__traceback__ for failure in noted] == [None] * builds
    later = begun(build)
    e2b.end()
    assert later.result(30) == e2b.asked[-1] and len(e2b.asked) == builds + 1


def test_who_builds_again_waits_ten_minutes_from_then(
    e2b: E2B,  # noqa: F811
    clock: SimpleNamespace,  # noqa: F811
) -> None:
    """While the first build ran there was hope, however long that took."""
    runs = [begun(build) for _ in range(2)]
    until(lambda: len(e2b.came) == 2)
    clock.now += 3000
    e2b.places = 0

    e2b.end(_failure('exit status 3'))
    until(lambda: len(e2b.asked) == 2)
    in_line(1)
    clock.now += 599
    time.sleep(0.1)
    in_line(1)
    clock.now += 1

    said = sorted(str(run.exception(30)) for run in runs)
    assert 'exit status 3' in said[0] and 'No place got free in 10 minutes' in said[1]


def test_a_step_that_fails_by_chance_costs_one_run(e2b: E2B) -> None:  # noqa: F811
    runs = [begun(build) for _ in range(4)]
    until(lambda: len(e2b.came) == 4)

    e2b.end(_failure('exit status 3'))
    e2b.end()

    assert [run.exception(30) is None for run in runs].count(False) == 1 and len(e2b.asked) == 2


@pytest.mark.parametrize('in_upload', [False, True])
def test_one_builds_again_each_time_that_the_network_ends_a_build(
    e2b: E2B,  # noqa: F811 - the fixture imported above
    in_upload: bool,
) -> None:
    runs = [begun(build) for _ in range(4)]
    until(lambda: len(e2b.came) == 4)

    for _ in range(2):
        lost = ConnectionError('gone')
        failure = _failure('No file arrived') if in_upload else lost
        failure.__cause__ = lost if in_upload else None
        e2b.end(failure)
    e2b.end()

    ended = [run.exception(30) for run in runs]
    assert sum(map(is_infrastructure_failure, filter(None, ended))) == ended.count(None) == 2
