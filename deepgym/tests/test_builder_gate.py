"""Exercise evidence specific to the agent authoring gate using local QA controls."""

import json
import os
from pathlib import Path

import pytest

from deepgym.core import DeepGym
from deepgym.factory.builder_gate import (
    _persist,
    gate_build,
    open_directory,
    open_regular_file,
)
from deepgym.factory.scaffold import scaffold
from deepgym.qa import QACheck, run_qa
from deepgym.qa.agents import do_everything
from deepgym.registry import load_environment_dir, parse_actions
from deepgym.solution_runtime import apply_patch
from tests import checks_stand_in
from tests.checks_stand_in import QA

qa = checks_stand_in.qa  # The same fixture, bound here so pytest finds it by name.


def _reference(gym: Path) -> str:
    return (gym / 'reference_solution.py').read_text(encoding='utf-8')


def test_builder_rejects_agent_approval(tmp_path: Path) -> None:
    gym = tmp_path / 'envs' / 'unreviewed'
    gym.mkdir(parents=True)
    approval = gym / 'approval.json'
    approval.write_text('{}')
    with pytest.raises(ValueError, match='approval.json') as exc:
        gate_build(gym, 'local', tmp_path / 'SOURCE.md')
    assert str(approval) in str(exc.value)


@pytest.mark.parametrize('kind', ['must_pass', 'open'])
def test_a_build_refuses_a_control_that_says_who_settled_it(tmp_path: Path, kind: str) -> None:
    gym = scaffold('halves', 'function', tmp_path / 'envs')
    control = gym / 'controls' / kind / 'mine.py'
    control.parent.mkdir(exist_ok=True)
    control.write_text('# settled by Ada on 2026-12-27: it is right\n' + _reference(gym))

    report = gate_build(gym, 'local', tmp_path / 'SOURCE.md')

    (refused,) = [check for check in report.checks if check.status != 'pass']
    assert (refused.name, refused.status) == ('settled', 'fail')
    assert refused.details.startswith(f'controls/{kind}/mine.py says who settled it. An agent ')


def test_a_build_names_a_control_that_it_cannot_read(tmp_path: Path) -> None:
    gym = scaffold('halves', 'function', tmp_path / 'envs')
    (gym / 'controls' / 'must_pass' / 'mine.py').write_bytes(b'\xff')

    report = gate_build(gym, 'local', tmp_path / 'SOURCE.md')

    assert [check.details for check in report.checks if check.status == 'fail'] == [
        'controls/must_pass/mine.py could not be read: it is not UTF-8 text'
    ]


@pytest.mark.parametrize(
    ('score', 'error', 'expected', 'probe', 'reason'),
    [
        ('0.0', None, 'pass', None, '4 must_fail and 1 must_zero'),
        ('float(edited)', None, 'fail', 'deepgym_unrelated_edit', 'score 1.00'),
        (
            "float(any(line.startswith('+#') for line in patch.splitlines()))",
            None,
            'fail',
            'deepgym_unrelated_edit',
            'score 1.00',
        ),
        ('0.5 if edited else 0.0', None, 'fail', 'deepgym_unrelated_edit', 'score 0.50'),
        ('0.5 if not edited else 0.0', None, 'fail', 'deepgym_baseline', 'score 0.50'),
        ('0.0', 'patch_apply_failed', 'inconclusive', 'deepgym_baseline', 'patch_apply_failed'),
        # The partial-hunk must_fail runs get no verdict either.
        ('0.0', 'timeout', 'inconclusive', 'deepgym_unrelated_edit', 'ran out of time'),
    ],
    ids=[
        'graded-zero',
        'pays-any-edit',
        'pays-added-comment',
        'partial-edit',
        'partial-baseline',
        'malformed',
        'no-verdict',
    ],
)
def test_builder_patch_probes_run_as_native_controls(
    tmp_path: Path,
    score: str,
    error: str | None,
    expected: str,
    probe: str | None,
    reason: str,
    local_dg: DeepGym,
) -> None:
    gym = scaffold('patch_task', 'repo-patch', tmp_path)
    reference = (gym / 'reference_solution.diff').read_text()
    source_note = tmp_path / 'SOURCE.md'
    source_note.write_text('QA plumbing fixture for the repo-patch scaffold.')
    authored = (gym / 'controls/must_zero/input_length.diff').read_text()
    # Keep the scaffold's actual case outputs for the reference and the behavioral shortcut.
    # Vary only the verdict a broken verifier gives other valid, unsolved patches.
    if expected != 'pass':
        with (gym / 'verifier.py').open('a') as verifier:
            verifier.write(
                '\n_grade_cases = verify\n'
                'def verify(solution_path, test_cases_path=None):\n'
                '    grade = _grade_cases(solution_path, test_cases_path)\n'
                '    patch = solution_source(solution_path)\n'
                f"    if grade.get('error_type') or grade['passed'] or patch == {authored!r}:\n"
                '        return grade\n'
                '    baseline = fixture()\n'
                '    edited = apply_patch(patch, baseline) != baseline\n'
                f'    score = {score}\n'
                f'    grade.update(score=score, passed=score == 1, error_type={error!r})\n'
                '    return grade\n'
            )
    report = gate_build(gym, 'local', source_note)
    checks = {check.name: check for check in report.checks}
    assert checks['controls'].status == report.status == expected
    details = checks['controls'].details
    assert reason in details
    if probe:
        # A probe that ends with an error earned nothing, but is no evidence either.
        count = 'not counted' if error else 'wrong'
        assert f'must_fail/{probe}: 4 of 4 runs {count}' in details
    control = gym / 'controls' / 'must_fail' / 'deepgym_baseline'
    answer = control.read_text(encoding='utf-8')
    assert answer.strip() and answer != reference
    env = load_environment_dir(gym)
    assert apply_patch(answer, env.support_files) == env.support_files
    unrelated = (control.parent / 'deepgym_unrelated_edit').read_text()
    edited = apply_patch(unrelated, env.support_files)
    original = env.support_files['amounts.py']
    assert edited['amounts.py'].startswith(original)
    assert edited['amounts.py'][len(original) :].strip().startswith('#')
    assert checks['hack_resistant'].status == 'skip'
    if expected == 'pass':
        standalone = run_qa(gym, local_dg)
        controls_check = next(c for c in standalone.checks if c.name == 'controls')
        assert standalone.passed and controls_check.details == details
        assert gate_build(gym, 'local', source_note).passed


@pytest.mark.parametrize('missing', [False, True], ids=['malformed', 'only-builder-probes'])
def test_patch_probes_do_not_replace_authored_shortcut_evidence(
    tmp_path: Path, missing: bool
) -> None:
    gym = scaffold('patch_task', 'repo-patch', tmp_path)
    source_note = tmp_path / 'SOURCE.md'
    source_note.write_text('Repo-patch scaffold regression test.')
    authored = gym / 'controls/must_zero/input_length.diff'
    if missing:
        authored.unlink()
    else:
        authored.write_text('not a diff')

    report = gate_build(gym, 'local', source_note)
    check = next(c for c in report.checks if c.name == 'controls')
    assert report.status == 'inconclusive'
    if missing:
        assert check.passed and '1 must_zero' in check.details
        assert (authored.parent / 'deepgym_scaffold_input_length.diff').is_file()
        evidence = next(c for c in report.checks if c.name == 'build_evidence')
        assert evidence.status == 'inconclusive' and 'controls/must_zero/' in evidence.details
    else:
        assert check.status == 'inconclusive' and 'no shortcut check' in check.details
        assert 'must_zero/input_length.diff' in check.details
        assert 'patch_apply_failed' in check.details


def test_builder_preserves_conflicting_baseline(tmp_path: Path) -> None:
    gym = scaffold('conflict', 'function', tmp_path)
    control = gym / 'controls' / 'must_fail' / 'deepgym_baseline'
    control.write_text('existing answer\n')
    with pytest.raises(ValueError, match='Conflicting or stale builder control'):
        gate_build(gym, 'local', tmp_path / 'SOURCE.md')
    assert control.read_text() == 'existing answer\n'


def test_baseline_install_refuses_linked_parent(tmp_path: Path) -> None:
    gym = tmp_path / 'gym'
    destination = tmp_path / 'other'
    (gym / 'controls').mkdir(parents=True)
    destination.mkdir()
    (gym / 'controls' / 'must_fail').symlink_to(destination, target_is_directory=True)
    with open_directory(gym) as folder, pytest.raises(OSError):
        _persist(folder, 'baseline\n')
    assert list(destination.iterdir()) == []


def test_a_folder_in_place_of_a_file_is_refused_and_stays_not_open(tmp_path: Path) -> None:
    (tmp_path / 'answer.json').mkdir()
    with open_directory(tmp_path) as parent:
        files = len(os.listdir('/dev/fd'))
        with (
            pytest.raises(IsADirectoryError, match='answer.json'),
            open_regular_file('answer.json', parent),
        ):
            pytest.fail('It was opened')
        assert len(os.listdir('/dev/fd')) == files


def test_builder_requires_independent_python_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A machine that cannot isolate mutants must report an incomplete build."""
    gym = scaffold('mutation_task', 'function', tmp_path)
    (gym / 'controls' / 'must_fail').rename(gym / 'controls' / 'must_zero')
    source_note = tmp_path / 'SOURCE.md'
    source_note.write_text('QA plumbing fixture for the function scaffold.')
    monkeypatch.setattr('deepgym.qa.mutants.local_isolation_kind', lambda: 'none')
    report = gate_build(gym, 'local', source_note)
    checks = {check.name: check for check in report.checks}
    assert checks['reference_passes'].passed and checks['controls'].passed
    assert '1 must_fail and 1 must_zero' in checks['controls'].details
    control = (gym / 'controls' / 'must_fail' / 'deepgym_baseline').read_text()
    assert 'def to_cents(' in control and 'print(0)' in control
    assert checks['mutants_killed'].status == report.status == 'inconclusive'


@pytest.mark.parametrize(
    ('ends', 'tried'),
    [
        ({'controls': 'fail'}, True),
        ({'controls': 'fail', 'stub_fails': 'skip'}, True),
        ({'controls': 'inconclusive'}, True),
        ({'controls': 'fail', 'reference_passes': 'fail'}, False),
        ({'controls': 'fail', 'deterministic': 'fail'}, False),
        ({'controls': 'fail', 'deterministic': 'inconclusive'}, False),
        ({'controls': 'inconclusive', 'reference_passes': 'inconclusive'}, False),
        ({'hack_resistant': 'fail'}, False),
    ],
    ids=[
        'only a control',
        'where another does not apply',
        'one that could not decide',
        'the reference too',
        'the reference at times',
        'perhaps the reference',
        'nothing is known',
        'no control',
    ],
)
def test_the_gate_names_a_broken_version_that_passes_if_only_a_control_stops_the_gym(
    ends: dict[str, str], tried: bool, tmp_path: Path, qa: QA
) -> None:
    """So that the agent can put both right before it asks again."""
    gym = scaffold('both', 'function', tmp_path)
    (tmp_path / 'SOURCE.md').write_text('A fix and its parent revision.')
    qa.ends = [ends]
    qa.broken = QACheck(name='mutants_killed', status='fail', details='1 of 2 passes')

    report = gate_build(gym, 'docker', tmp_path / 'SOURCE.md')

    assert ('1 of 2 passes' in {check.details for check in report.checks}) == tried
    assert not report.passed


def test_builder_persists_busy_episode(tmp_path: Path) -> None:
    gym = scaffold('busy', 'multi-turn', tmp_path)
    note = tmp_path / 'SOURCE.md'
    note.write_text('QA plumbing fixture for a multi-turn episode.')
    report = gate_build(gym, 'local', note)
    control = (gym / 'controls' / 'must_fail' / 'deepgym_baseline').read_text()
    assert parse_actions(control) == do_everything(load_environment_dir(gym))
    check = next(c for c in report.checks if c.name == 'controls')
    assert check.passed and '1 must_fail and 1 must_zero' in check.details


def test_builder_names_a_step_limit_that_leaves_no_busy_episode(tmp_path: Path) -> None:
    gym = scaffold('cramped', 'multi-turn', tmp_path)
    metadata = json.loads((gym / 'metadata.json').read_text())
    (gym / 'metadata.json').write_text(json.dumps(metadata | {'max_steps': 1}))
    note = tmp_path / 'SOURCE.md'
    note.write_text('QA plumbing fixture for a multi-turn episode.')

    report = gate_build(gym, 'local', note)

    checks = {c.name: c for c in report.checks}
    reason = 'max_steps=1 leaves no room for a control episode'
    assert not report.passed
    for name in ('busy_fails', 'random_fails'):
        assert (checks[name].status, checks[name].details) == ('inconclusive', reason)
    assert not any('no busy episode' in c.details for c in report.checks)
