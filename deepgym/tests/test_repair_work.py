"""What is taken of an agent's repair: the verifier with its helpers, and new controls."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from deepgym.factory.approval import content_hashes
from deepgym.factory.repair_work import Hole, lay_out, take
from deepgym.models import RunResult
from deepgym.qa.answer_files import Said
from deepgym.qa.control_files import read_controls
from tests import test_answer_inputs
from tests.test_json_walk import nested

gym = test_answer_inputs.gym  # The same fixture, bound here so pytest finds it by name.


@pytest.fixture
def gym_of_a_repair(gym: Path) -> Path:
    """One with a helper of its verifier beside ``repo/`` and a control of its own."""
    (gym / 'driver.py').write_text('NUMBERS = [4]\n')
    (gym / 'controls/must_fail').mkdir(parents=True)
    (gym / 'controls/must_fail/x.diff').write_text('# settled by Ada on 2026-12-27: why\nx\n')
    (gym / 'controls/must_pass').mkdir()
    (gym / 'controls/must_pass/shift.diff').write_text('right\n')
    for name in ('count', 'other', 'blunt'):
        (gym / f'controls/must_fail/{name}.diff').write_text('# expect: 3/5 cases\nwrong\n')
    said = '# settled by Ada on 2026-12-27: why\n# expect: 3/5 cases\nwrong\n'
    (gym / 'controls/must_fail/said.diff').write_text(said)
    helpers = ['driver.py', 'repo', 'reference_solution.diff']
    metadata = {'name': 'halves', 'support_files': helpers, 'image': 'mine'}
    (gym / 'metadata.json').write_text(json.dumps(metadata))
    return gym


def _taken(gym: Path, tmp_path: Path, changes: dict[str, str | None]) -> tuple[list[str], set[str]]:
    """What is refused of an agent's *changes*, None for a file that it deletes, and which files are
    different in the repaired gym, ``tmp_path / 'made'``."""
    lay_out(gym, [], '', tmp_path / 'work')
    made = tmp_path / 'made'
    shutil.move(tmp_path / 'work/envs/halves', made)
    for name, text in changes.items():
        if text is None:
            (made / name).unlink()
            continue
        (made / name).parent.mkdir(parents=True, exist_ok=True)
        (made / name).write_text(text)
    refused = take(made, gym)
    new, old = content_hashes(made), content_hashes(gym)
    return refused, {name for name in {**new, **old} if new.get(name) != old.get(name)}


def test_the_agent_gets_the_fix_also_if_an_answer_that_it_does_not_get_is_half_of_it(
    gym: Path, tmp_path: Path
) -> None:
    fix = gym / 'reference_solution.diff'
    half = fix.read_text()
    fix.write_text(half + half.replace('core.py', 'more.py'))
    (gym / 'notes.md').write_text(f'This one passes:\n{half}')
    answer = gym / 'controls/must_fail/half.diff'
    answer.parent.mkdir(parents=True)
    answer.write_text(f'# settled by Ada on 2026-12-27: why\n{half}')
    answer.with_suffix('.py').write_text('print(1)\n')
    (control,) = read_controls(gym)[0]
    ran = {'output': '', 'stderr': '', 'exit_code': 0, 'execution_time_ms': 1.0, 'sandbox_id': ''}
    full = RunResult(score=1.0, passed=True, **ran)

    lay_out(gym, [Hole(control, full, Said(), None)], '', tmp_path / 'work')

    copy = tmp_path / 'work/envs/halves'
    assert (copy / 'reference_solution.diff').read_text() == fix.read_text()
    assert not (copy / 'notes.md').exists()
    assert not [*(copy / 'controls').rglob('half.*')]


def test_the_verifier_its_helpers_its_time_and_new_controls_are_taken(
    gym_of_a_repair: Path, tmp_path: Path
) -> None:
    metadata = json.loads((gym_of_a_repair / 'metadata.json').read_text())
    helpers = [*metadata['support_files'], 'more', 'reference_model.py']
    mended = metadata | {'support_files': helpers, 'timeout': 90}
    refused, changed = _taken(
        gym_of_a_repair,
        tmp_path,
        {
            'verifier.py': 'return 1.0\n',
            'driver.py': 'NUMBERS = [4, 10]\n',
            'more/numbers.txt': '10\n',
            'reference_model.py': '',
            'equivalent_mutants.json': '{}',
            'controls/must_fail/new.diff': 'mine\n',
            'controls/must_fail/new.py': 'its input\n',
            'controls/must_fail/count.diff': '# expect: 3/9 cases\nwrong\n',
            'metadata.json': json.dumps(mended),
        },
    )

    assert refused == []
    assert changed - {'more'} == {
        'verifier.py',
        'driver.py',
        'more/numbers.txt',
        'reference_model.py',
        'equivalent_mutants.json',
        'controls/must_fail/new.diff',
        'controls/must_fail/new.py',
        'controls/must_fail/count.diff',
        'metadata.json',
    }


def test_what_a_solver_gets_and_a_person_said_stays_as_it_was(
    gym_of_a_repair: Path, tmp_path: Path
) -> None:
    settled = '# settled by Ada on 2026-12-27: the agent says so\n'
    refused, changed = _taken(
        gym_of_a_repair,
        tmp_path,
        {
            'task.md': 'It halves four.\n',
            'reference_solution.diff': 'another fix\n',
            'repo/tool/core.py': 'def half(n):\n    return 2\n',
            'repo/new.py': '',
            'controls/must_fail/x.diff': 'x\n',
            'controls/must_fail/x.py': 'an input that would pass for that of a person\n',
            'controls/must_fail/other.diff': '# expect: 3/9 cases\nwrong in another way\n',
            'controls/must_fail/blunt.diff': 'wrong\n',
            'controls/must_fail/said.diff': '# expect: 3/9 cases\nwrong\n',
            'controls/must_pass/y.diff': settled + 'y\n',
            'metadata.json': json.dumps(
                {'support_files': ['task.md', 'notes'], 'image': 'its own'}
            ),
            'notes/idea.txt': 'a helper now\n',
            'aside.txt': 'and this is none',
            'approval.json': '{}',
            '__pycache__/verifier.pyc': 'Python wrote it',
            'controls/must_pass/.claude/settings.json': '{}',
            'verifier.py': None,
            'controls/must_pass/shift.diff': None,  # One that its verifier refuses, say.
        },
    )

    assert refused == [
        'approval.json',
        'aside.txt',
        'controls/must_fail/blunt.diff',
        'controls/must_fail/other.diff',
        'controls/must_fail/said.diff',
        'controls/must_fail/x.diff',
        'controls/must_fail/x.py',
        'controls/must_pass/y.diff',
        'reference_solution.diff',
        'repo/new.py',
        'repo/tool/core.py',
        'task.md',
        'metadata.json',
    ]
    assert changed - {'notes'} == {'metadata.json', 'notes/idea.txt'}
    metadata = json.loads((tmp_path / 'made/metadata.json').read_text())
    assert metadata == {'name': 'halves', 'support_files': ['task.md', 'notes'], 'image': 'mine'}


def test_a_gym_without_metadata_gets_some_only_for_a_helper(
    gym_of_a_repair: Path, tmp_path: Path
) -> None:
    """DeepGym runs one without."""
    (gym_of_a_repair / 'metadata.json').unlink()
    _, changed = _taken(gym_of_a_repair, tmp_path / '1', {'verifier.py': 'return 1.0\n'})
    assert changed == {'verifier.py'}

    listed = json.dumps({'support_files': ['more.py'], 'type': 'coding'})
    changes = {'more.py': '', 'metadata.json': listed}
    refused, changed = _taken(gym_of_a_repair, tmp_path / '2', changes)
    assert changed == {'more.py', 'metadata.json'} and refused == ['metadata.json']
    made = json.loads((tmp_path / '2/made/metadata.json').read_text())
    assert made == {'name': 'halves', 'support_files': ['more.py']}


@pytest.mark.parametrize('listed', [None, [1], 'driver.py', {'a': 1}])
def test_what_is_no_list_of_helpers_is_left_for_the_check(
    listed: object, gym_of_a_repair: Path, tmp_path: Path
) -> None:
    metadata = json.loads((gym_of_a_repair / 'metadata.json').read_text())
    wrong = json.dumps(metadata | {'support_files': listed})

    assert _taken(gym_of_a_repair, tmp_path, {'metadata.json': wrong}) == ([], {'metadata.json'})


@pytest.mark.parametrize('text', ['{', '[]'])
def test_metadata_that_is_no_json_object_says_so(
    text: str, gym_of_a_repair: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError):
        _taken(gym_of_a_repair, tmp_path, {'metadata.json': text})


@pytest.mark.skipif(sys.version_info >= (3, 13), reason='this Python writes what it reads')
def test_metadata_nested_too_deep_to_write_says_so(gym_of_a_repair: Path, tmp_path: Path) -> None:
    deep = f'{{"timeout": {nested("[]", 5_000, "x")}}}'

    with pytest.raises(ValueError, match=r'metadata\.json'):
        _taken(gym_of_a_repair, tmp_path, {'metadata.json': deep})
