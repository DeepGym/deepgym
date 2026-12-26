"""In local mode a repo patch's mutants run in the confined judge a function's mutants use, and
an episode's not at all."""

import sys
from difflib import unified_diff
from pathlib import Path
from unittest.mock import Mock

import pytest

from deepgym.cli import main
from deepgym.core import DeepGym
from deepgym.factory.approval import APPROVAL_FILE, approval_check
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QAOptions, run_qa
from deepgym.qa.mutants import OUT_OF_REACH
from deepgym.qa.patch_mutants import patch_mutation_check
from deepgym.qa.report import MUTANTS_CHECK
from deepgym.registry import load_environment_dir
from deepgym.solution_runtime import apply_patch
from tests.test_qa_mutants import needs_sandbox


@needs_sandbox
def test_local_patch_mutants_run_in_a_confined_judge_with_their_control(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a function's mutants do. The client that grades everything else stays unconfined."""
    gym = scaffold('amounts', 'repo-patch', tmp_path)
    run_batch, judges = DeepGym.run_batch, []

    def record(dg: DeepGym, *args: object, **options: object) -> object:
        judges.append((dg is local_dg, dg._local_executor.confined))
        return run_batch(dg, *args, **options)

    monkeypatch.setattr(DeepGym, 'run_batch', record)
    check = patch_mutation_check(load_environment_dir(gym), local_dg)
    assert check.passed, check.details
    assert judges == [(False, True)] * 2  # The reference as the control, then its mutants.
    assert not local_dg._local_executor.confined


@needs_sandbox
def test_a_patch_gym_can_be_approved_with_its_mutants_in_local_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym = scaffold('amounts', 'repo-patch', tmp_path)
    monkeypatch.setenv('DEEPGYM_QA_DIR', str(tmp_path / 'reports'))
    flags = ['--mode', 'local', '--mutants', '--approve', '--by', 'Jane Doe']
    monkeypatch.setattr(sys, 'argv', ['deepgym', 'qa', str(gym), *flags])

    main()

    check = approval_check(gym)
    assert check.status == 'pass' and MUTANTS_CHECK not in check.details
    approval = (gym / APPROVAL_FILE).read_text(encoding='utf-8')
    assert 'native patch mutants killed in local mode' in approval


_IN_PROCESS = """
_grade = verify
def verify(solution_path, test_cases_path=None):
    files = apply_patch(solution_source(solution_path), fixture())
    exec(files['amounts.py'], {})  # Runs the patched module inside the judge.
    return _grade(solution_path, test_cases_path)
"""


@needs_sandbox
def test_local_patch_mutants_stay_contained_when_the_verifier_runs_them_in_process(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('amounts', 'repo-patch', tmp_path)
    marker = tmp_path / 'escaped.txt'
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(_IN_PROCESS)
    files, reference = load_environment_dir(gym).patch_files, gym / 'reference_solution.diff'
    fixed = apply_patch(reference.read_text(), files)['amounts.py']
    fixed += f'\ntry:\n    open({str(marker)!r}, "x").close()\nexcept OSError:\n    pass\n'
    lines = (files['amounts.py'].splitlines(True), fixed.splitlines(True))
    reference.write_text(''.join(unified_diff(*lines, 'a/amounts.py', 'b/amounts.py')))
    env = load_environment_dir(gym)
    assert local_dg.run(env, reference.read_text()).score == 1.0
    assert marker.exists()  # Ordinary local grading runs the judge itself unconfined.
    marker.unlink()

    check = patch_mutation_check(env, local_dg)

    assert 'native patch mutants killed in local mode' in check.details and check.details[0] != '0'
    assert not marker.exists()


@needs_sandbox
def test_a_verifier_the_confined_judge_cuts_off_is_told_why_no_mutant_is_judged(
    tmp_path: Path, local_dg: DeepGym
) -> None:
    gym = scaffold('amounts', 'repo-patch', tmp_path)
    log = tmp_path / 'grades.log'
    with (gym / 'verifier.py').open('a') as verifier:
        verifier.write(
            '\n_grade = verify\ndef verify(solution_path, test_cases_path=None):\n'
            f'    open({str(log)!r}, "a").close()\n'
            '    return _grade(solution_path, test_cases_path)\n'
        )
    env = load_environment_dir(gym)
    assert local_dg.run(env, env.reference_solution or '').score == 1.0 and log.exists()

    check = patch_mutation_check(env, local_dg)

    assert check.status == 'inconclusive'
    assert check.details.startswith('amounts.py: reference control ')
    assert check.details.endswith(OUT_OF_REACH)


def test_a_sandbox_providers_failed_control_is_not_blamed_on_the_local_sandbox(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There the control starts as ordinary grading does, so nothing more is out of its reach."""
    env = load_environment_dir(scaffold('amounts', 'repo-patch', tmp_path))
    failed = Mock(backend='docker')
    failed.run_batch.return_value.results = [local_dg.run(env, '')]
    monkeypatch.setattr('deepgym.qa.patch_mutants.mutation_runner', lambda dg, name: failed)

    check = patch_mutation_check(env, local_dg)

    assert check.status == 'inconclusive'
    assert 'reference control' in check.details and OUT_OF_REACH not in check.details


def test_an_episodes_mutants_stay_refused_in_local_mode(
    tmp_path: Path, local_dg: DeepGym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A confined judge would hold the final verifier alone: a session's actions run on the host."""
    gym = scaffold('amounts', 'multi-turn', tmp_path)
    monkeypatch.setattr(
        'deepgym.qa.episode_mutants.replay_write', lambda *a: pytest.fail('a mutant ran')
    )

    report = run_qa(gym, local_dg, QAOptions(reruns=0, mutants=True))

    (check,) = [check for check in report.checks if check.name == MUTANTS_CHECK]
    assert check.status == 'inconclusive'
    assert check.details.startswith('Local session actions and the verifier run on the host.')
