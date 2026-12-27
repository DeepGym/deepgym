"""A folder that no task declared costs nobody points: whatever keeps it from going over, the run is
graded without it and says so. Only where the provider failed nothing is graded, as the answer may
lie there."""

from __future__ import annotations

import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxDiedError, SandboxError, SandboxUnreachableError
from deepgym.sandboxes import ExecResult, SandboxTimeoutError
from tests.harbor_folder_support import FOLDER, agent, failing, graded, grader, restores
from tests.test_harbor_isolation import _RUN_TESTS as RUN_TESTS

# In the command that packs the folder, and in the one that puts it in place.
FILES = f'["{FOLDER}", []]'


class _ClientError(Exception):
    """As the client of some provider raises it: no error of DeepGym's own."""


FAILURES = [
    (ExecResult(1, 'No space left on device'), 'No space left on device'),
    (SandboxTimeoutError('command exceeded 600s'), 'command exceeded 600s'),
    (SandboxDiedError('the sandbox is gone'), 'the sandbox is gone'),
    (_ClientError('invalid argument'), 'invalid argument'),
]
IDS = ['refused', 'too slow', 'died', 'an error of the client']


@pytest.mark.parametrize(('failure', 'why'), FAILURES, ids=IDS)
def test_the_folder_cannot_be_packed(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, failure: ExecResult | Exception, why: str
) -> None:
    result, box = graded(local_dg, monkeypatch, failing(agent(), FILES, failure))

    assert result.passed and result.has_verdict and not restores(box)
    said, tests = result.stderr.splitlines()
    assert said.startswith('Not handed over to the tests: ') and why in said and tests == 'test log'


@pytest.mark.parametrize(
    'needle', [f'ls -A {FOLDER}', 'base64 /opt'], ids=['the look into it', 'the way to us']
)
def test_the_folder_cannot_be_looked_at_or_read_back(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, needle: str
) -> None:
    left = agent()
    real, seen = left.exec, 0

    def exec_(command: str, **kwargs: object) -> ExecResult:
        nonlocal seen
        seen += needle in command
        if needle in command and seen == 1 + needle.startswith('base64'):  # The first is /app's.
            raise SandboxTimeoutError('command exceeded 60s')
        return real(command, **kwargs)

    left.exec = exec_  # type: ignore[method-assign]
    result, box = graded(local_dg, monkeypatch, left)
    assert result.passed and not restores(box)
    assert result.stderr.startswith('Not handed over to the tests: ')


@pytest.mark.parametrize(('failure', 'why'), FAILURES, ids=IDS)
def test_the_folder_cannot_be_put_in_place(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch, failure: ExecResult | Exception, why: str
) -> None:
    """The first grader may be full or gone, so a new one grades without the folder."""
    left = agent((FILES, f"Left by the agent: '{FOLDER}': 2 files, 9 bytes"))
    first = failing(grader(), FILES, failure)
    result, second = graded(local_dg, monkeypatch, left, None, first, grader())

    assert result.passed and result.has_verdict and not restores(second)
    there, said, tests = result.stderr.splitlines()
    assert there.endswith('2 files, 9 bytes') and tests == 'test log'
    assert said.startswith('Not handed over to the tests: ') and why in said
    assert first.deleted and not any(RUN_TESTS in command for command in first.commands)


def test_a_provider_that_fails_on_the_way_gives_no_verdict(
    local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = SandboxUnreachableError('E2B can not be reached')
    result, _ = graded(local_dg, monkeypatch, failing(agent(), FILES, down))
    assert not result.has_verdict and 'can not be reached' in result.output

    with pytest.raises(SandboxError, match='Could not hand over /logs/artifacts: E2B can not'):
        graded(local_dg, monkeypatch, agent(), None, failing(grader(), FILES, down))


def test_a_cut_archive_is_no_zero(local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch) -> None:
    left = failing(agent(), FILES, SandboxError('the output came back cut'))
    result, _ = graded(local_dg, monkeypatch, left)
    assert result.passed and 'came back cut' in result.stderr
