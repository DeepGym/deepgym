"""``deepgym harbor grade`` prints each grade, and deletes every sandbox and template it
started, the snapshots its runs took included, also on an error or Ctrl-C, naming what it
deleted and what it could not."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from deepgym.exceptions import DeepGymError, SandboxDiedError
from deepgym.harbor.grade_gym import GradeGym
from deepgym.harbor.patch_grade import grade_patches
from tests.e2b_image_support import Template
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    FIX,
    OTHER,
    RUN_TESTS,
    STALE,
    e2b_fixture,
    grade_command,
    stub_registry,
    task_env,
)
from tests.test_harbor_snapshot import Service, _task, snapshot_service  # noqa: F401
from tests.test_sandboxes import FakeSandbox


def test_the_command_writes_each_grade_and_the_ids_it_deleted_as_json(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    e2b.answers = ((RUN_TESTS, '1 passed'), *e2b.answers)

    assert grade_command(monkeypatch, tmp_path, FIX, b'', options='--json') == 0

    printed = json.loads(capsys.readouterr().out)
    (template,) = e2b.deleted_templates
    assert printed['task'] == 'task'
    graded = [
        (p['patch'], p['applied'], p['verdict'], p['reward'], p['stderr'])
        for p in printed['patches']
    ]
    assert graded == [
        ('a.diff', True, 'scored', 1.0, '1 passed'),
        ('b.diff', True, 'scored', 1.0, '1 passed'),
    ]
    assert sorted(printed['deleted_sandboxes']) == sorted(box.id for box in e2b.boxes)
    assert printed['deleted_templates'] == [template] and printed['not_deleted'] == []
    assert printed['kept_templates'] == [] and not Template.builds  # the template built is gone


def test_the_command_prints_the_tests_logs_a_row_per_patch_and_the_ids_it_deleted(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reward = ('for name in reward.json', 'reward.json\n{"reward": 0.5, "passed": 3}\n')
    e2b.answers = ((RUN_TESTS, 'collected 3 items\n3 passed'), reward)

    def act(box: FakeSandbox, diff: bytes) -> None:
        if diff == OTHER:
            raise ConnectionError('E2B could not be reached')

    e2b.act = act

    # Exit 1: one patch did not apply. It would be 2 for the lost connection alone.
    assert grade_command(monkeypatch, tmp_path, FIX, STALE, OTHER) == 1

    lines = capsys.readouterr().out.splitlines()
    assert lines[1:11] == [
        '',
        '  Stderr of a.diff:',
        '    collected 3 items',
        '    3 passed',
        '',
        'ANSWER  APPLIED  REWARD  VERDICT                     DETAILS',
        'a.diff  yes      0.5000  scored                      '
        'reward.json: 0.5 (tests/test.sh exit 0)',
        '        components: reward=0.5, passed=3',
        'b.diff  no       -       not graded                  git apply exited 1: the patch '
        'does not fit the code in the image',
        'c.diff  -        -       no verdict (unknown_error)  E2B could not be reached',
    ]
    deleted = lines[12].removeprefix('Deleted sandboxes: ').split(', ')
    assert sorted(deleted) == sorted(box.id for box in e2b.boxes) and len(deleted) == 4
    assert lines[13:] == [f'Deleted templates: {e2b.deleted_templates[0]}']


def test_the_command_names_a_ready_template_it_kept(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    name, _ = image_template('python:stable')  # another run's, ready

    assert grade_command(monkeypatch, tmp_path, FIX) == 0

    assert capsys.readouterr().out.splitlines()[-2:] == [
        'Deleted templates: none',
        f'Kept templates (ready before, other runs may use them): {name}',
    ]
    assert name in Template.builds and not e2b.deleted_templates


@pytest.mark.parametrize('stop', ['build error', 'Ctrl-C'])
def test_a_build_that_fails_or_is_interrupted_is_deleted(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stop: str,
) -> None:
    started: list[str] = []
    sdk = sys.modules['e2b']

    def build(template: Template, name: str, **options: object) -> None:
        started.append(name)
        raise KeyboardInterrupt if stop == 'Ctrl-C' else sdk.BuildException('build failed')

    monkeypatch.setattr(Template, 'build', classmethod(lambda cls, *a, **k: build(*a, **k)))

    assert grade_command(monkeypatch, tmp_path, FIX) == (130 if stop == 'Ctrl-C' else 2)

    assert e2b.deleted_templates == started and len(started) == 1 and not e2b.boxes
    assert f'Deleted templates: {started[0]}' in capsys.readouterr().err


def test_no_concurrency_is_refused_before_anything_starts(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert grade_command(monkeypatch, tmp_path, FIX, options='--concurrency 0') == 2

    assert 'Error: --concurrency must be >= 1' in capsys.readouterr().err
    assert not Template.builds and not e2b.deleted_templates and not e2b.boxes


@pytest.mark.parametrize('read', [True, False], ids=['read', 'read by nobody'])
def test_ctrl_c_while_grading_deletes_the_live_sandboxes_and_the_template(
    e2b: E2B,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    read: bool,
) -> None:
    """Ctrl-C reaches the command while it waits for the first patch, and the second
    patch's agent still works: its sandbox is deleted at once, which ends the command in
    it, as E2B does, so the command need not wait out the agent's timeout. Nor does it need
    anybody who reads what it says: the same Ctrl-C ends a ``| tee``."""
    working = threading.Event()
    waited: list[bool] = []
    killed: list[bool] = []

    def act(box: FakeSandbox, diff: bytes) -> None:
        if diff == FIX:
            waited.append(working.wait(10))
            if not read:
                reader, writer = os.pipe()
                os.close(reader)
                monkeypatch.setattr(sys, 'stderr', open(writer, 'w'))
            raise KeyboardInterrupt
        working.set()
        deadline = time.monotonic() + 10
        while not box.deleted and time.monotonic() < deadline:
            time.sleep(0.01)
        killed.append(box.deleted)
        raise SandboxDiedError('the sandbox was deleted')

    e2b.act = act

    assert grade_command(monkeypatch, tmp_path, FIX, OTHER) == 130

    assert waited == [True]  # the two agents worked at once
    assert killed == [True] and len(e2b.boxes) == 2 and all(box.deleted for box in e2b.boxes)
    (template,) = e2b.deleted_templates
    assert not Template.builds
    if not read:
        return
    err = capsys.readouterr().err
    assert '\nStopped. Deleting what this made.\n' in err.partition('Deleted sandboxes: ')[0]
    assert f'Deleted templates: {template}' in err
    assert 'Deleted sandboxes: ' in err and all(box.id in err for box in e2b.boxes)


@pytest.mark.parametrize('reference', [None, ('reference.diff', FIX)])
def test_a_ctrl_c_that_another_thread_is_told_of_stops_the_grading_too(
    reference: tuple[str, bytes] | None, monkeypatch: pytest.MonkeyPatch, heeds_ctrl_c: None
) -> None:
    """The system may choose any, and that ends no wait of the main thread."""
    stopped, in_time = threading.Event(), []

    def grade(*_: object) -> None:
        time.sleep(0.2)
        signal.pthread_kill(threading.get_ident(), signal.SIGINT)
        in_time.append(stopped.wait(10))

    monkeypatch.setattr('deepgym.harbor.patch_grade._grade_answer', grade)
    gym = types.SimpleNamespace(build=lambda env: (), stop=stopped.set)
    with pytest.raises(KeyboardInterrupt):
        grade_patches(None, [('a.diff', FIX)], gym, 1, reference)

    assert in_time == [True]


def test_after_a_stop_no_sandbox_starts_and_one_starting_is_deleted(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = GradeGym('e2b')
    agent_env, _, _ = gym.build(task_env(tmp_path))

    def stopped_while_it_starts(*args: object, **kwargs: object) -> FakeSandbox:
        gym.stop()
        return e2b.open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr('deepgym.core.open_sandbox', stopped_while_it_starts)
    for _ in range(2):
        with pytest.raises(DeepGymError, match='interrupted'):
            gym.open_sandbox(agent_env)

    (box,) = e2b.boxes  # the second was refused before it started
    assert box.deleted


def test_what_could_not_be_deleted_is_named_and_fails_the_command(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(name: str) -> None:
        raise sys.modules['e2b'].SandboxException('E2B is down')

    monkeypatch.setattr(sys.modules['e2b'].Sandbox, 'delete_snapshot', refuse)
    e2b.act = lambda box, diff: setattr(box, 'delete_result', False)

    assert grade_command(monkeypatch, tmp_path, FIX, options='--json') == 2

    printed = json.loads(capsys.readouterr().out)
    (agent,) = e2b.agents()
    assert printed['patches'][0]['verdict'] == 'scored'
    assert printed['not_deleted'] == [agent.id, *Template.builds]
    assert agent.id not in printed['deleted_sandboxes'] and printed['deleted_templates'] == []


def test_a_snapshot_a_grade_takes_is_deleted_with_the_rest(
    tmp_path: Path, service: Service
) -> None:
    gym = GradeGym('e2b')

    (grade,) = grade_patches(_task(tmp_path), [('fix', FIX)], gym, 1)
    cleanup = gym.clean_up()

    assert (grade.verdict, grade.reward) == ('scored', 1.0)
    assert cleanup.deleted_templates == ['saved:tag'] and cleanup.not_deleted == []
    assert service.events.count('drop saved:tag') == 2  # by its run, then confirmed gone
