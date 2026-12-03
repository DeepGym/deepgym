"""Changelog fragments fold into CHANGELOG.md at release time, and nothing is lost."""

import sys
from pathlib import Path

import pytest

scripts_dir = Path(__file__).resolve().parent.parent / 'scripts'
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from fold_changelog import fold, read_fragment, repeated_entries  # noqa: E402

REPO_FRAGMENTS = Path(__file__).resolve().parent.parent / 'changelog.d'
OLD = '# Changelog\n\nIntro line.\n\n## 0.7.0 (2026-12-03)\n\n- Old entry.\n'


def _fragments(tmp_path: Path, **texts: str) -> Path:
    folder = tmp_path / 'changelog.d'
    folder.mkdir()
    (folder / '.gitkeep').touch()
    for name, text in texts.items():
        (folder / f'{name}.md').write_text(text)
    return folder


def test_fragments_fold_into_a_new_section_above_the_newest_release(tmp_path: Path) -> None:
    folder = _fragments(
        tmp_path,
        b_fix='### Fixed\n\n- Second fix.\n',
        a_both='### Fixed\n\n- First fix,\n  on two lines.\n\n### Added\n\n- A feature.\n',
        c_change='### Changed\n\n- A change.\n- Another change.\n',
    )
    changelog = tmp_path / 'CHANGELOG.md'
    changelog.write_text(OLD)

    fold('0.7.1', '2026-12-04', changelog, folder)

    assert changelog.read_text() == (
        '# Changelog\n\nIntro line.\n\n'
        '## 0.7.1 (2026-12-04)\n\n'
        '### Added\n\n- A feature.\n\n'
        '### Changed\n\n- A change.\n- Another change.\n\n'
        '### Fixed\n\n- First fix,\n  on two lines.\n\n- Second fix.\n\n'
        '## 0.7.0 (2026-12-03)\n\n- Old entry.\n'
    )
    assert [path.name for path in folder.iterdir()] == ['.gitkeep']


@pytest.mark.parametrize(
    ('text', 'problem'),
    [
        ('### Removed\n\n- Gone.\n', "bad.md:1: '### Removed' is not a first ### Added"),
        ('### Fixed\n\n- One.\n\n### Fixed\n\n- Two.\n', "bad.md:5: '### Fixed' is not a first"),
        ('- A bullet with no heading.\n', "bad.md:1: '- A bullet with no heading.'"),
        # A release heading in a fragment would fold in as a release the gate then accepts.
        ('### Fixed\n\n- Fix.\n\n## 0.7.2 (2026-12-05)\n', "bad.md:5: '## 0.7.2 (2026-12-05)'"),
        ('## Fixed\n\n- Fix.\n', "bad.md:1: '## Fixed'"),
        ('### Fixed\n\n- Fix.\n   ## 0.7.2 (2026-12-05)\n', "bad.md:4: '   ## 0.7.2"),
        ('### Fixed\n\nProse with no entry.\n', "bad.md:3: 'Prose with no entry.'"),
        ('### Fixed\n\n  Indented with no entry.\n', "bad.md:3: '  Indented with no entry.'"),
        ('### Fixed\n\n### Added\n\n- One.\n', 'needs a ### heading with text under it'),
        ('\n', 'needs a ### heading with text under it'),
    ],
)
def test_a_malformed_fragment_stops_the_fold_and_changes_nothing(
    tmp_path: Path, text: str, problem: str
) -> None:
    folder = _fragments(tmp_path, good='### Fixed\n\n- Fine.\n', bad=text)
    changelog = tmp_path / 'CHANGELOG.md'
    changelog.write_text(OLD)

    with pytest.raises(ValueError, match='bad.md') as raised:
        fold('0.7.1', '2026-12-04', changelog, folder)

    assert problem in str(raised.value)
    assert changelog.read_text() == OLD
    assert sorted(path.name for path in folder.iterdir()) == ['.gitkeep', 'bad.md', 'good.md']


def test_a_release_with_no_fragment_is_refused(tmp_path: Path) -> None:
    changelog = tmp_path / 'CHANGELOG.md'
    changelog.write_text(OLD)

    with pytest.raises(ValueError, match='no fragment'):
        fold('0.7.1', '2026-12-04', changelog, _fragments(tmp_path))

    assert changelog.read_text() == OLD


@pytest.mark.parametrize('stray', ['fix.MD', 'fix.txt', 'notes'])
def test_a_file_that_is_not_a_fragment_stops_the_fold(tmp_path: Path, stray: str) -> None:
    folder = _fragments(tmp_path, good='### Fixed\n\n- Fine.\n')
    (folder / stray).write_text('### Fixed\n\n- Would be left unreleased.\n')
    changelog = tmp_path / 'CHANGELOG.md'
    changelog.write_text(OLD)

    with pytest.raises(ValueError, match=f"holds \\['{stray}'\\]"):
        fold('0.7.1', '2026-12-04', changelog, folder)

    assert changelog.read_text() == OLD
    assert (folder / 'good.md').exists()


def test_a_released_version_is_not_folded_again(tmp_path: Path) -> None:
    folder = _fragments(tmp_path, good='### Fixed\n\n- Fine.\n')
    changelog = tmp_path / 'CHANGELOG.md'
    changelog.write_text(OLD)

    with pytest.raises(ValueError, match='already has a "## 0.7.0 \\(date\\)" section'):
        fold('0.7.0', '2026-12-04', changelog, folder)

    assert changelog.read_text() == OLD
    assert (folder / 'good.md').exists()


@pytest.mark.parametrize('path', sorted(REPO_FRAGMENTS.glob('*.md')), ids=lambda path: path.name)
def test_every_fragment_in_the_repo_folds(path: Path) -> None:
    # A malformed fragment fails its own PR, not the release.
    assert read_fragment(path)


def test_two_versions_of_one_entry_are_found(tmp_path: Path) -> None:
    folder = _fragments(
        tmp_path,
        old='### Fixed\n\n- A crash is gone. It was there.\n',
        new='### Fixed\n\n- A crash is gone. It was there on macOS too.\n- Another fix.\n',
        other='### Added\n\n- A feature. A crash is gone.\n',
    )

    assert repeated_entries(folder.glob('*.md')) == ['A crash is gone']


def test_no_entry_is_in_two_repo_fragments() -> None:
    # Two versions of one entry, as a merge can leave, would both be released.
    assert repeated_entries(REPO_FRAGMENTS.glob('*.md')) == []


def test_the_repo_changelog_starts_at_a_release() -> None:
    # A PR that still adds an Unreleased line to CHANGELOG.md fails here, not at the release.
    head, _, rest = (REPO_FRAGMENTS.parent / 'CHANGELOG.md').read_text().partition('\n## ')
    assert '\n- ' not in head
    assert rest[:1].isdigit()
