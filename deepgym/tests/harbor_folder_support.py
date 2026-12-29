"""Stand-in runs of a Harbor task whose agent uses the folder /logs/artifacts."""

from __future__ import annotations

import pytest

from deepgym.core import DeepGym
from deepgym.harbor import HarborEnvironment, HarborTask
from deepgym.models import RunResult
from deepgym.sandboxes import ExecResult
from tests.test_harbor import HELLO
from tests.test_harbor_isolation import _ENCODED, _PASS, _RUN_TESTS, _box
from tests.test_sandboxes import FakeSandbox

FOLDER = '/logs/artifacts'
HOLDS_TWO = (f'ls -A {FOLDER}', '2\n')
# Only the commands that run the hooks, pack the outputs and unpack them hold these. The setup has
# already loaded their programs.
RUNS, PACKS, UNPACKS = '[{"argv"', " pack '", " unpack '"


def grader() -> FakeSandbox:
    """A grader's sandbox whose tests give full marks."""
    return _box(_PASS, (_RUN_TESTS, 'test log'))


def graded(
    dg: DeepGym,
    monkeypatch: pytest.MonkeyPatch,
    left: FakeSandbox,
    update: dict[str, object] | None = None,
    *graders: FakeSandbox,
) -> tuple[RunResult, FakeSandbox]:
    """Run a script on a task with *update* in the agent's sandbox *left* and in *graders*, by
    default one that passes. Return the last grader's too."""
    graders = graders or (grader(),)
    boxes = iter((left, *graders))
    monkeypatch.setattr(dg, 'open_sandbox', lambda env: next(boxes))
    task = HarborTask.from_dir(HELLO).model_copy(update=update or {})
    result = dg.run(HarborEnvironment.from_task(task), 'true')
    return result, graders[-1]


def restores(box: FakeSandbox) -> list[int]:
    """The commands of *box* that put the folder's files in place."""
    return [i for i, c in enumerate(box.commands) if "'install'" in c and f'["{FOLDER}", []]' in c]


def failing(box: FakeSandbox, needle: str, failure: ExecResult | Exception) -> FakeSandbox:
    """*box*, which now ends the command with *needle* in *failure*."""
    real = box.exec

    def exec_(command: str, **kwargs: object) -> ExecResult:
        if needle not in command:
            return real(command, **kwargs)
        if isinstance(failure, Exception):
            raise failure
        return failure

    box.exec = exec_  # type: ignore[method-assign]
    return box


def agent(*answers: tuple[str, str]) -> FakeSandbox:
    """An agent's sandbox that left two files in the folder."""
    return _box(HOLDS_TWO, _ENCODED, *answers)
