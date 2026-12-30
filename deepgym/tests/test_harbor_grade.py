"""Grading patches on one build of a Harbor task, against stand-in E2B sandboxes: one build
serves every patch, each patch gets fresh sandboxes, up to ``--concurrency`` at once, a patch
that does not apply is reported and the others go on, and each grade is what a run of the
patch gives."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.glossary import no_verdict_reason
from deepgym.harbor.grade_gym import GradeGym
from deepgym.harbor.patch_grade import _SKIPPED, apply_script, grade_patches
from tests.e2b_image_support import Template
from tests.harbor_grade_support import (  # noqa: F401
    E2B,
    FIX,
    GRADER_SETUP,
    OTHER,
    RUN_TESTS,
    STALE,
    e2b_fixture,
    grade_command,
    stub_registry,
    task_env,
)
from tests.test_sandboxes import FakeSandbox

_COMPONENTS = ('for name in reward.json', 'reward.json\n{"reward": 0.5, "passed": 3}\n')
_LOG = 'collected 4 items\nFAILED tests/test_outputs.py::test_round_trip'


def test_one_build_serves_every_patch(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    exists = Template.exists

    def counted(cls: type[Template], name: str) -> bool:
        asked.append(name)
        return exists(name)

    monkeypatch.setattr(Template, 'exists', classmethod(counted))
    gym = GradeGym('e2b')

    grades = grade_patches(task_env(tmp_path), [('a', FIX), ('b', OTHER), ('c', b'')], gym, 2)

    (template,) = Template.builds
    assert len(asked) == len(set(asked))  # E2B is asked about a template once, not per patch
    assert e2b.images == [template] * 6
    assert [grade.reward for grade in grades] == [1.0, 1.0, 1.0]


@pytest.mark.parametrize('shared', ['ready', 'building elsewhere', 'old SDK'])
def test_a_grade_deletes_only_templates_no_other_run_uses(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: str
) -> None:
    """Another run's template of the task's image, under the name every run of it shares,
    is never deleted: a ready one is reused and kept; when another run is still building it,
    or an older SDK can't tell it is ready (no Template.list_builds), the grade builds one under
    a name of its own and deletes that."""
    from deepgym.sandboxes.e2b.images import image_template

    name, _ = image_template('python:stable')
    if shared == 'building elsewhere':
        del Template.builds[name]
        Template.pending = 'building'
    elif shared == 'old SDK':
        monkeypatch.delattr(Template, 'list_builds')
    gym = GradeGym('e2b')

    grade_patches(task_env(tmp_path), [('a', FIX)], gym, 1)
    cleanup = gym.clean_up()

    if shared == 'ready':
        assert (cleanup.kept_templates, cleanup.deleted_templates) == ([name], [])
    else:
        (own,) = cleanup.deleted_templates
        assert own != name and own not in Template.builds and cleanup.kept_templates == []
    assert name not in e2b.deleted_templates


def test_a_build_after_the_grade_is_not_the_grade_s(e2b: E2B, tmp_path: Path) -> None:
    from deepgym.sandboxes.e2b.images import image_template

    gym = GradeGym('e2b')
    grade_patches(task_env(tmp_path), [('a', FIX)], gym, 1)
    (own,) = Template.builds
    name, _ = image_template('python:stable')  # a run's own build, under the shared name

    assert gym.clean_up().deleted_templates == [own] and list(Template.builds) == [name]


def test_each_patch_gets_a_fresh_agent_and_grader_sandbox(e2b: E2B, tmp_path: Path) -> None:
    gym = GradeGym('e2b')

    grade_patches(task_env(tmp_path), [('a', FIX), ('b', OTHER), ('c', FIX)], gym, 3)

    agents, graders = e2b.agents(), e2b.graders()
    assert len(agents) == len(graders) == 3 and len({*map(id, agents), *map(id, graders)}) == 6
    assert all(sum('agent.sh' in c for c in box.commands) == 1 for box in agents)
    assert all(sum(RUN_TESTS in c for c in box.commands) == 1 for box in graders)
    assert all(box.deleted for box in e2b.boxes)


@pytest.mark.parametrize(('options', 'at_once'), [('', 4), ('--concurrency 2', 2)])
def test_up_to_concurrency_sandboxes_are_open_at_once(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: str, at_once: int
) -> None:
    """One patch more than may run at once. Each agent keeps its sandbox until that many
    agents have started, then for a second more, in which a pool that took one more patch
    would start it; so the last patch starts only when one of the others is done."""
    changed = threading.Condition()
    started: list[FakeSandbox] = []

    def act(box: FakeSandbox, diff: bytes) -> None:
        with changed:
            started.append(box)
            changed.notify_all()
            changed.wait_for(lambda: len(started) >= at_once, timeout=10)
            changed.wait_for(lambda: len(started) > at_once, timeout=1)

    e2b.act = act

    assert grade_command(monkeypatch, tmp_path, *[FIX] * (at_once + 1), options=options) == 0
    assert e2b.most_open == at_once and len(started) == at_once + 1


@pytest.mark.parametrize(
    ('code', 'reason'),
    [
        (1, 'git apply exited 1: the patch does not fit the code in the image'),
        (
            128,
            'git apply exited 128, most likely as this is no patch, or a broken one: a wrong line '
            'count, or no newline at its end. If your answer is no patch, give a script that makes '
            'it, in a file that ends in .sh',
        ),
        (2, 'git apply exited 2'),
        (
            127,
            'git apply exited 127: the image has no git. Install it there, or give the answer as a '
            'script, in a file that ends in .sh',
        ),
        (
            _SKIPPED,
            'git apply skipped a file outside the work directory, a folder in a git repository',
        ),
        (None, 'git apply did not end within the agent timeout'),
    ],
)
def test_a_patch_that_does_not_apply_is_not_graded_and_the_others_go_on(
    e2b: E2B, tmp_path: Path, code: int | None, reason: str
) -> None:
    e2b.exits = {STALE: code}

    fix, stale, empty = grade_patches(
        task_env(tmp_path), [('fix', FIX), ('stale', STALE), ('empty', b'')], GradeGym('e2b'), 1
    )

    assert (stale.applied, stale.verdict, stale.reward, stale.reason) == (
        False,
        'not graded',
        None,
        reason,
    )
    assert [(g.applied, g.verdict, g.reward) for g in (fix, empty)] == [(True, 'scored', 1.0)] * 2
    assert len(e2b.agents()) == 3 and len(e2b.graders()) == 2


# The random name each staged file gets.
_STAGED = re.compile(r'(?<=/opt/deepgym-staging/)[0-9a-f]{32}')


def _sandboxes(e2b: E2B) -> list[tuple[str | None, bool, list[str]]]:
    """Each sandbox opened so far: the image it booted, whether it had internet and the
    commands it was given, with the staged files' random names left out."""
    return [
        (image, internet, [_STAGED.sub('', command) for command in box.commands])
        for box, image, internet in zip(e2b.boxes, e2b.images, e2b.internet, strict=True)
    ]


@pytest.mark.parametrize('grader', ['components', 'judged zero', 'no verdict'])
def test_the_grade_is_the_one_a_run_of_the_patch_gets(
    e2b: E2B, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grader: str
) -> None:
    """Compared with a run of the patch by the client a run uses, on the same stand-ins and
    a task whose verifier has an image of its own: the same sandboxes, from the same images,
    with the internet the run gives both, given the same commands; and what that run gives:
    reward.json's components and the tests' log, a test.sh exit that is the agent's 0, and
    a grader that can't start, which gives no verdict to an applied patch."""
    expected = {
        'components': (0.5, {'reward': 0.5, 'passed': 3.0}, 'scored', None, _LOG),
        'judged zero': (0.0, None, 'scored', 'policy_sandbox_failure', _LOG),
        'no verdict': (None, None, 'no verdict', 'sandbox_error', ''),
    }[grader]
    monkeypatch.delenv('DEEPGYM_HARBOR_STRICT', raising=False)
    e2b.answers = ((RUN_TESTS, _LOG), _COMPONENTS)
    if grader != 'components':
        e2b.codes = {RUN_TESTS if grader == 'judged zero' else GRADER_SETUP: 7}
    env = task_env(tmp_path, '[verifier.environment]\ncpus=2\nmemory_mb=4096\n')

    (run,) = DeepGym(mode='e2b').run_batch(env, [apply_script(FIX)]).results
    ran = _sandboxes(e2b)
    (grade,) = grade_patches(env, [('fix', FIX)], GradeGym('e2b'), 1)

    (agent_image, agent_online, _), (grader_image, grader_online, _) = ran
    assert agent_image != grader_image and agent_online and grader_online
    assert _sandboxes(e2b)[len(ran) :] == ran
    got = (grade.reward, grade.reward_components, grade.verdict, grade.error_type, grade.stderr)
    assert got == expected and grade.applied is True
    assert grade.reward == (run.score if run.has_verdict else None)
    assert grade.reward_components == run.reward_components
    assert grade.verdict == ('scored' if run.has_verdict else 'no verdict')
    assert grade.error_type == run.error_type and grade.details == run.output
    assert grade.reason == (None if run.has_verdict else no_verdict_reason(run.error_type))
    assert grade.stderr == run.stderr


# Git with no user or system settings, and its notes in German where git has them.
_GIT_ENV = {
    **os.environ,
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
    'LC_ALL': 'de_DE.UTF-8',
}


def _run(command: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, cwd=cwd, env=_GIT_ENV, capture_output=True, text=True, check=check
    )


@pytest.mark.skipif(shutil.which('git') is None, reason='needs git')
def test_the_agent_script_applies_the_diff_with_git(tmp_path: Path) -> None:
    def run(diff: bytes) -> int:
        return _run(['bash', '-c', apply_script(diff)], tmp_path, check=False).returncode

    _run(['git', 'init', '-q'], tmp_path)
    (tmp_path / 'app.py').write_text('broken\n')
    assert apply_script(b' \n') == ''
    assert run(STALE) == 1 and (tmp_path / 'app.py').read_text() == 'broken\n'
    assert run(FIX) == 0 and (tmp_path / 'app.py').read_text() == 'fixed\n'


@pytest.mark.skipif(shutil.which('git') is None, reason='needs git')
def test_a_patch_with_a_file_outside_a_work_directory_below_the_repo_top_does_not_apply(
    tmp_path: Path,
) -> None:
    """There git apply skips, and exits 0 on, a file outside the work directory, and on a
    diff written relative to the work directory; the agent script exits _SKIPPED, in German
    too. A file inside applies, though git's note on it holds the skip's words mid-line."""
    work = tmp_path / 'pkg'
    work.mkdir()
    inside = 'pkg/Skipped patch.py'
    for path in (inside, 'top.py'):
        (tmp_path / path).write_text('broken\n')
    for command in ('init -q', 'add .', '-c user.email=a@b -c user.name=a commit -qm base'):
        _run(['git', *command.split()], tmp_path)
    for path in (inside, 'top.py'):
        (tmp_path / path).write_text('fixed\n')
    both = _run(['git', 'diff'], tmp_path).stdout.encode()
    inner = _run(['git', 'diff', '--', inside], tmp_path).stdout.encode()
    relative = _run(['git', 'diff', '--relative'], work).stdout.encode()

    def run(diff: bytes) -> tuple[int, str]:
        _run(['git', 'checkout', '-q', '.'], tmp_path)
        code = _run(['bash', '-c', apply_script(diff)], work, check=False).returncode
        return code, (tmp_path / inside).read_text()

    assert run(both)[0] == run(relative)[0] == _SKIPPED
    assert run(inner) == (0, 'fixed\n')
