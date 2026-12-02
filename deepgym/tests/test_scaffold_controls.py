"""Applicability and persistence of packaged scaffold answers used by builder QA."""

from pathlib import Path

import pytest

from deepgym.factory.scaffold import Kind, scaffold
from deepgym.factory.scaffold_controls import SCAFFOLD_CONTROL_PREFIX, scaffold_zero_controls
from deepgym.registry import load_environment_dir


@pytest.mark.parametrize(
    ('kind', 'relative'),
    [
        ('function', 'must_fail/equal_neighbors.py'),
        ('repo-patch', 'must_zero/input_length.diff'),
        ('multi-turn', 'must_zero/input_length.json'),
    ],
)
def test_replacing_an_authored_control_keeps_the_packaged_answer(
    tmp_path: Path, kind: Kind, relative: str
) -> None:
    gym = scaffold('real_name', kind, tmp_path)
    original = gym / 'controls' / relative
    packaged = original.read_text(encoding='utf-8')
    original.write_text('replacement from the workspace', encoding='utf-8')
    env = load_environment_dir(gym)
    target = Path('controls/must_zero') / (SCAFFOLD_CONTROL_PREFIX + original.name)
    assert scaffold_zero_controls(gym, env) == {target: packaged}

    duplicate = gym / target.parent / 'authored'
    duplicate.parent.mkdir(exist_ok=True)
    duplicate.write_bytes(packaged.encode('utf-8'))
    assert scaffold_zero_controls(gym, env) == {}
    (gym / target).write_text('stale reserved file', encoding='utf-8')
    assert scaffold_zero_controls(gym, env) == {target: packaged}


def test_function_control_matches_the_requested_callable(tmp_path: Path) -> None:
    gym = scaffold('probability', 'function', tmp_path)
    (gym / 'task.md').write_text('Implement pass_at_k(n, c, k).')
    reference = gym / 'reference_solution.py'
    reference.write_text('def pass_at_k(n, c, k): return c / n\ndef longest_run(xs): return 0\n')
    assert scaffold_zero_controls(gym, load_environment_dir(gym)) == {}
    (gym / 'task.md').write_text('Implement longest_run(values).')
    reference.write_text('def longest_run(x, y): return 0\n')
    assert scaffold_zero_controls(gym, load_environment_dir(gym)) == {}
    reference.write_text('def longest_run(x, optional=False): return 0\n')
    (gym / 'task.md').write_text('Compute the length of the longest increasing run.')
    assert scaffold_zero_controls(gym, load_environment_dir(gym))
    script = scaffold('script', 'script', tmp_path)
    (script / 'task.md').write_text('Read stdin and print longest_run(values).')
    assert scaffold_zero_controls(script, load_environment_dir(script)) == {}


def test_patch_control_must_apply_to_files_the_reference_changes(tmp_path: Path) -> None:
    gym = scaffold('changes', 'repo-patch', tmp_path)
    (gym / 'controls/must_zero/input_length.diff').unlink()
    # The packaged patch still applies to runs.py, but the reference edits another file.
    (gym / 'reference_solution.diff').write_text(
        '--- a/variants.py\n+++ b/variants.py\n@@ -0,0 +1 @@\n+# Updated\n'
    )
    assert scaffold_zero_controls(gym, load_environment_dir(gym)) == {}
    (gym / 'repo/runs.py').write_text('def different(): return 0\n')
    (gym / 'reference_solution.diff').write_text(
        '--- a/runs.py\n+++ b/runs.py\n@@ -1 +1 @@\n'
        '-def different(): return 0\n+def different(): return 1\n'
    )
    assert scaffold_zero_controls(gym, load_environment_dir(gym)) == {}


def test_episode_control_needs_a_matching_reference_write_and_allowed_action(
    tmp_path: Path,
) -> None:
    gym = scaffold('episode', 'multi-turn', tmp_path)
    (gym / 'controls/must_zero/input_length.json').unlink()
    env = load_environment_dir(gym)
    assert (
        scaffold_zero_controls(gym, env.model_copy(update={'allowed_actions': {'bash', 'done'}}))
        == {}
    )
    actions = gym / 'reference_actions.json'
    source = actions.read_text()
    for other in (source.replace('runs.py', 'other.py'), source.replace('longest_run', 'other_fn')):
        actions.write_text(other)
        assert scaffold_zero_controls(gym, load_environment_dir(gym)) == {}
