"""The gate's line about the files under ``repo/``: whether they are those of the commit."""

from pathlib import Path

import pytest

from deepgym.factory.source_files import source_check
from tests.source_repo import FILES, OLD, commit, git, new


def test_the_gate_says_which_files_are_those_of_the_commit(
    fixed_project: Path, tmp_path: Path
) -> None:
    files = ('pay/plan.py', 'pay/words.txt', 'LICENSE')
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', *files) == 0
    gym, note = tmp_path / 'due', tmp_path / 'SOURCE.md'
    fix, before = git(fixed_project, 'rev-parse', 'HEAD'), git(fixed_project, 'rev-parse', 'HEAD^')
    blob = git(fixed_project, 'rev-parse', 'HEAD:LICENSE')  # not each id in a note is a commit's
    note.write_text(f'Fix: {fix[:9]}. Before it: `{before}`. The licence: {blob}')

    whole = source_check(fixed_project, gym, note)
    (gym / 'repo/driver.py').write_text('')
    (gym / 'repo/LICENSE').write_text('MIT, cut\nby the agent\n')
    (gym / 'repo/pay/words.txt').write_bytes(FILES['pay/words.txt'].replace(b'\n', b'\r\n'))
    cut = source_check(fixed_project, gym, note)

    assert whole and (whole.status, whole.details) == (
        'pass',
        f'3 of 3 files under repo/ are those of commit {before[:12]}, byte for byte',
    )
    assert cut and (cut.status, cut.details) == (
        'pass',
        f'1 of 4 files under repo/ are those of commit {before[:12]}, byte for byte. The others: '
        'LICENSE (2 lines added, 1 left out), driver.py (not in that commit), '
        'pay/words.txt (other line ends, or the same lines in another order)',
    )


@pytest.mark.parametrize('says', ['Fix: {fix}', 'Copied from {fix}^', '`{last}~2`, see {last}'])
def test_a_note_that_names_the_fix_means_the_commit_before_it(
    fixed_project: Path, tmp_path: Path, says: str
) -> None:
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay') == 0
    note = tmp_path / 'SOURCE.md'
    before = git(fixed_project, 'rev-parse', 'HEAD^')[:12]
    fix = git(fixed_project, 'rev-parse', '--short', 'HEAD')
    last = commit(fixed_project, {'pay/words.txt': b'later'}, 'another change')
    note.write_text(says.format(fix=fix, last=last))

    check = source_check(fixed_project, tmp_path / 'due', note)

    said = f'3 of 3 files under repo/ are those of commit {before}, byte for byte'
    assert check and check.details == said


@pytest.mark.parametrize('kind', ['sha1', 'sha256'])
def test_a_file_is_known_without_its_first_folders(
    fixed_project: Path, tmp_path: Path, kind: str
) -> None:
    repo, gym, note = tmp_path / 'other', tmp_path / 'due', tmp_path / 'SOURCE.md'
    git(tmp_path, 'init', '-q', f'--object-format={kind}', repo.name)
    note.write_text(commit(repo, {'src/pay/plan.py': OLD, 'src/api/plan.py': b'x\n'}, 'two'))
    gym_files = {'pay/plan.py': OLD, 'plan.py': b'x\n', 'api/plan.py': b'y\n'}
    for name, data in gym_files.items():
        (gym / 'repo' / name).parent.mkdir(parents=True, exist_ok=True)
        (gym / 'repo' / name).write_bytes(data)

    check = source_check(repo, gym, note)
    (gym / 'repo/plan.py').write_text('neither')
    none = source_check(repo, gym, note)

    assert check and check.details.startswith('2 of 3 files under repo/ are those of commit ')
    assert check.details.endswith('The others: api/plan.py (1 line added, 1 left out)')
    assert none and 'plan.py (none of the 2 files of that name there)' in none.details


def test_a_piece_of_the_grader_among_the_files_is_named(
    fixed_project: Path, tmp_path: Path
) -> None:
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay/plan.py') == 0
    gym, note = tmp_path / 'due', tmp_path / 'SOURCE.md'
    note.write_text(git(fixed_project, 'rev-parse', 'HEAD^'))
    for name in ('driver.py', 'notes.py'):
        (gym / 'repo' / name).write_text('')
    verifier = "FILES = ('pay/plan.py', 'driver.py', 'notes.py')\nENTRY = {}\n"

    said = []
    for entry in ('driver.py', 'pay/plan.py'):  # The verifier starts its own, or the project's.
        (gym / 'verifier.py').write_text(verifier.format(repr(entry)))
        check = source_check(fixed_project, gym, note)
        said.append(check.details if check else '')

    others = 'The others: driver.py (not in that commit), notes.py (not in that commit)'
    assert said[0].endswith(
        f'{others}. verifier.py itself uses driver.py: a piece of the grader belongs beside '
        'repo/, and not in it'
    )
    assert said[1].endswith(others)


def test_the_gate_says_why_it_could_not_compare(fixed_project: Path, tmp_path: Path) -> None:
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay/plan.py') == 0
    gym, note = tmp_path / 'due', tmp_path / 'SOURCE.md'

    unnamed, no_repo = source_check(fixed_project, gym, note), source_check(None, gym, note)
    (gym / 'repo/pay/plan.py').unlink()

    assert unnamed and unnamed.status == 'skip' and 'SOURCE.md names no commit' in unnamed.details
    assert no_repo and no_repo.status == 'skip' and 'no Git repository' in no_repo.details
    assert source_check(fixed_project, gym, note) is None, 'a gym without files of a repository'


def test_a_partial_clone_is_said_and_ends_no_build(
    fixed_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It has the names of the files, and not all of the files."""
    assert new(fixed_project, tmp_path, '--from', 'HEAD^', '--files', 'pay/plan.py') == 0
    gym, note, partial = tmp_path / 'due', tmp_path / 'SOURCE.md', tmp_path / 'partial'
    note.write_text(git(fixed_project, 'rev-parse', 'HEAD^'))
    (gym / 'repo/pay/plan.py').write_text('cut')
    git(fixed_project, 'config', 'uploadpack.allowFilter', 'true')
    git(
        tmp_path,
        'clone',
        '-q',
        '--no-checkout',
        '--filter=blob:none',
        fixed_project.as_uri(),
        'partial',
    )

    compared = source_check(partial, gym, note)
    refused = new(partial, tmp_path / 'other', '--from', 'HEAD^', '--files', 'pay/plan.py')

    assert compared and compared.status == 'skip' and 'a partial clone?' in compared.details
    assert refused != 0 and 'a partial clone?' in capsys.readouterr().err
